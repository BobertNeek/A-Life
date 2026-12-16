//! Explicit player promotion through the existing durable-founder checkpoint
//! transform. The catalog owns its assets independently of world save slots.
use crate::{GameAppShellError, GpuLiveBrainRuntime, StagedCanonicalNewGame};
#[cfg(feature = "bevy-app")]
use alife_core::{ArchiveCheckpointDisposition, Blake3Digest, BrainCapacityClass, OrganismId};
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Breed {
    pub(crate) name: String,
    mode: BrainCheckpointMode,
    genome: CreatureGenome,
    assets: AssetManifest,
    checkpoint: GpuBrainSaveState,
    learned: GpuBrainAssetRef,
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

#[cfg(feature = "bevy-app")]
pub(crate) fn tier_badge(class_id: BrainClassId) -> &'static str {
    if class_id == BrainCapacityClass::N512_ID {
        "N512"
    } else if class_id == BrainCapacityClass::N1024_ID {
        "N1024"
    } else if class_id == BrainCapacityClass::N2048_ID {
        "N2048"
    } else if class_id == BrainScaleTier::Large4096.default_class_id() {
        "N4096"
    } else {
        "Unknown"
    }
}

impl Breed {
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
}

fn invalid(message: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: message.into() }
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
    breed.genome.validate_contract()?;
    breed.checkpoint.validate()?;
    let root = path.parent().ok_or_else(|| invalid("Missing breed directory"))?;
    breed.assets.validate_with_root(root)?;
    breed.learned.validate()?;
    if !breed.assets.entries.iter().any(|e| e.asset_id == breed.learned.asset_id) {
        return Err(invalid("Durable cognitive asset is missing"));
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
                badge: tier_badge(breed.checkpoint.capacity_class_id),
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
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 26 || name.chars().any(char::is_control) {
        return Err(invalid("Invalid breed name"));
    }
    if !runtime.persistence_idle_for_shutdown() {
        return Err(invalid("Checkpoint publication is in progress"));
    }
    let seed = runtime.world().seed();
    let backend = runtime.new_staging_like_live()?;
    let store = GpuCheckpointAssetStore::new(directory)?;
    let (genome, source) = if let Some(digest) = archived {
        archived_checkpoint(runtime, digest, directory)?
    } else {
        let record = runtime
            .world()
            .organism_registry()
            .get(organism)
            .filter(|r| r.lifecycle().is_alive() && adult(r))
            .ok_or_else(|| invalid("A living adult is required"))?;
        let genome = record.genome().clone();
        if !supported_capacity_class_id(genome.foundation.brain_class_id) {
            return Err(invalid("Unsupported founder capacity"));
        }
        (genome, runtime.checkpoint_brain(organism, &store)?)
    };
    let mut assets = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut assets, source.manifest_entries)?;
    let persistent_id =
        OrganismId(if source.save_state.organism_id.raw() == 16_777_213 { 16_777_212 } else { 16_777_213 });
    let mut session = GpuAuthoritativeSession::new(backend, GpuSessionConsumerKind::Gameplay);
    let durable =
        store.clone_durable_founder(&mut session, &assets, &source.save_state, persistent_id, seed, Tick::ZERO)?;
    let learned =
        durable.durable_cognitive_state.ok_or_else(|| invalid("Checkpoint has no durable cognitive state"))?;
    let mut assets = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut assets, durable.checkpoint.manifest_entries)?;
    let breed = Breed {
        name: name.into(),
        mode: BrainCheckpointMode::DurableLearnedFounder,
        genome,
        assets,
        checkpoint: durable.checkpoint.save_state,
        learned,
    };
    breed.assets.validate_with_root(directory)?;
    let file = fs::OpenOptions::new().create_new(true).write(true).open(directory.join("breed.json"))?;
    serde_json::to_writer(&file, &breed).map_err(|e| invalid(e.to_string()))?;
    file.sync_all()?;
    Ok(())
}

#[cfg(feature = "bevy-app")]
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

#[cfg(feature = "bevy-app")]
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
    for (summary, receipt) in staged.save.creatures.iter_mut().zip(&mut staged.receipt.founders) {
        let record = WorldOrganismRecord::newborn(
            summary.organism_id,
            receipt.world_entity_id,
            breed.genome.clone(),
            phenotype.clone(),
            Tick::ZERO,
        )
        .map_err(|e| invalid(e.to_string()))?;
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
    let breed_root = breed_path.parent().ok_or_else(|| invalid("Missing breed directory"))?;
    let source_store = GpuCheckpointAssetStore::new(breed_root)?;
    let store = GpuCheckpointAssetStore::new(asset_root)?;
    let learned = source_store.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let mut session = GpuAuthoritativeSession::new(clone_backend, GpuSessionConsumerKind::Gameplay);
    let mut checkpoints = Vec::with_capacity(save.creatures.len());
    for creature in &save.creatures {
        let mut cloned = source_store
            .clone_durable_founder(
                &mut session,
                &breed.assets,
                &breed.checkpoint,
                creature.organism_id,
                save.deterministic_seed,
                world.tick(),
            )?
            .checkpoint;
        for entry in &cloned.manifest_entries {
            copy_asset(breed_root, asset_root, &entry.relative_path)?;
        }
        let fresh = newborn
            .creatures
            .iter()
            .find(|r| r.organism_id == creature.organism_id)
            .and_then(|r| r.gpu_brain.as_ref())
            .and_then(|b| b.exact_cognitive_state.as_ref())
            .ok_or_else(|| invalid("New founder is missing its canonical birth state"))?;
        let mut exact = store.read_exact_cognitive_state(&newborn.assets, fresh)?;
        exact.predictor = learned.predictor.clone();
        cloned.attach_exact_cognitive_state(&store, &exact)?;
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

fn copy_asset(from: &Path, to: &Path, relative: &str) -> Result<(), GameAppShellError> {
    let to = to.join(relative);
    if to.is_file() {
        return Ok(());
    }
    fs::create_dir_all(to.parent().ok_or_else(|| invalid("Missing checkpoint directory"))?)?;
    let mut input = fs::File::open(from.join(relative))?;
    match fs::OpenOptions::new().create_new(true).write(true).open(to) {
        Ok(mut out) => {
            std::io::copy(&mut input, &mut out)?;
            out.sync_all()?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

#[cfg(all(test, feature = "gpu-tests", feature = "bevy-app", debug_assertions))]
mod tests {
    use super::*;
    use crate::{CanonicalNewGameLaunchRequest, NewGameFounderSelection};
    use alife_core::{ArchiveLearnedCapturePolicy, SensorProfile};
    use alife_gpu_backend::GpuRuntimeProfile;

    fn assert_promoted_adult_founds_world(
        label: &str,
        tier: BrainScaleTier,
        source_founder: NewGameFounderSelection,
        seed: u64,
        breed_name: &str,
        expected_badge: &str,
        tick_after_restore: bool,
    ) {
        let root = std::env::temp_dir().join(format!(
            "alife-breed-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
        ));
        fs::create_dir(&root).unwrap();
        let request = |s, pop, file| CanonicalNewGameLaunchRequest {
            world_seed: s,
            population: pop,
            disable_age_death: false,
            save_path: root.join(file),
            asset_root: root.clone(),
            config: crate::new_game_lifecycle::gpu_new_game_config_for_tier(s, tier),
            assets: AssetManifest::empty(),
        };
        let mut source =
            crate::stage_phase3_new_game_with_founder(request(seed, 3, "source.json"), source_founder).unwrap();
        assert_eq!(source.save.config.brain_class, tier);
        source.world.prepare_island_family_capture().unwrap();
        let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
        let runtime = GpuLiveBrainRuntime::new_profiled_archived(
            backend,
            source.world,
            seed,
            tier,
            SensorProfile::GroundedObjectSlotsV1,
            alife_archive::LineageLibraryConfig::profile_default(root.join("source-lineage")),
            format!("source-{label}-world"),
            ArchiveLearnedCapturePolicy::GeneticOnly,
        )
        .unwrap();
        let catalog = root.join("founder-breeds");
        let directory = catalog.join(format!("breed-{label}"));
        fs::create_dir_all(&directory).unwrap();
        let manifest_path = directory.join("breed.json");
        let mut app = bevy::prelude::App::new();
        app.insert_non_send_resource(crate::bevy_shell::ProductionGpuBrainRuntimeResource { runtime });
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
        assert_eq!(gpu_brain.capacity_class_id, tier.default_class_id());
        assert!(gpu_brain.exact_cognitive_state.is_some());
        if tick_after_restore {
            target.runtime.tick().unwrap();
            assert_eq!(target.runtime.world().tick(), Tick::new(1));
        }
        drop(target);
        fs::remove_dir_all(root).unwrap();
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
