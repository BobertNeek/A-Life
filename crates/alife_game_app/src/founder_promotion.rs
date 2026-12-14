//! Explicit player promotion through the existing durable-founder checkpoint
//! transform. The catalog owns its assets independently of world save slots.
use crate::{GameAppShellError, GpuLiveBrainRuntime, StagedCanonicalNewGame};
#[cfg(feature = "bevy-app")]
use alife_core::{ArchiveCheckpointDisposition, Blake3Digest, OrganismId};
use alife_core::{
    BrainCheckpointMode, BrainClassId, BrainScaleTier, CreatureGenome, Tick, Validate,
};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_runtime::{
    merge_gpu_checkpoint_manifest_entries, GpuAuthoritativeSession, GpuCheckpointAssetStore,
    GpuSessionConsumerKind,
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

pub(crate) fn tier_badge(class_id: BrainClassId) -> &'static str {
    if class_id == alife_core::BrainCapacityClass::N512_ID {
        "N512"
    } else if class_id == alife_core::BrainCapacityClass::N1024_ID {
        "N1024"
    } else if class_id == alife_core::BrainCapacityClass::N2048_ID {
        "N2048"
    } else if class_id == BrainScaleTier::Large4096.default_class_id() {
        "N4096"
    } else {
        "Unknown"
    }
}

impl Breed {
    pub(crate) fn brain_scale_tier(&self) -> Result<BrainScaleTier, GameAppShellError> {
        let checkpoint_tier = brain_scale_tier_for_class_id(self.checkpoint.capacity_class_id)
            .ok_or_else(|| invalid("Unsupported durable founder capacity"))?;
        let genome_tier = brain_scale_tier_for_class_id(self.genome.foundation.brain_class_id)
            .ok_or_else(|| invalid("Unsupported durable founder genome capacity"))?;
        if checkpoint_tier != genome_tier {
            return Err(invalid(
                "Durable founder capacity mismatch between checkpoint and genome",
            ));
        }
        Ok(checkpoint_tier)
    }
}

fn invalid(message: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend {
        message: message.into(),
    }
}

pub(crate) fn read(path: &Path) -> Result<Breed, GameAppShellError> {
    let file = fs::File::open(path)?;
    if file.metadata()?.len() > 16 * 1024 * 1024 {
        return Err(invalid("Breed manifest exceeds its size limit"));
    }
    let breed: Breed = serde_json::from_reader(file).map_err(|error| invalid(error.to_string()))?;
    if breed.mode != BrainCheckpointMode::DurableLearnedFounder
        || !supported_capacity_class_id(breed.checkpoint.capacity_class_id)
    {
        return Err(invalid("Unsupported durable founder"));
    }
    breed.brain_scale_tier()?;
    breed.genome.validate_contract()?;
    breed.checkpoint.validate()?;
    let root = path
        .parent()
        .ok_or_else(|| invalid("Missing breed directory"))?;
    breed.assets.validate_with_root(root)?;
    breed.learned.validate()?;
    if !breed
        .assets
        .entries
        .iter()
        .any(|entry| entry.asset_id == breed.learned.asset_id)
    {
        return Err(invalid("Durable cognitive asset is missing"));
    }
    Ok(breed)
}

#[cfg(feature = "bevy-app")]
pub(crate) fn choices(root: &Path) -> Vec<BreedChoice> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut breeds = entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("breed-"))
        .filter_map(|entry| {
            let path = entry.path().join("breed.json");
            let breed = read(&path).ok()?;
            let tier = breed.brain_scale_tier().ok()?;
            let badge = tier_badge(breed.checkpoint.capacity_class_id);
            Some(BreedChoice {
                name: breed.name,
                path,
                tier,
                badge,
            })
        })
        .collect::<Vec<_>>();
    breeds.sort_by(|left, right| {
        left.name
            .cmp(&right.name)
            .then_with(|| left.path.cmp(&right.path))
    });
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
            .filter(|record| record.lifecycle().is_alive() && adult(record))
            .ok_or_else(|| invalid("A living adult is required"))?;
        let genome = record.genome().clone();
        if !supported_capacity_class_id(genome.foundation.brain_class_id) {
            return Err(invalid("Unsupported founder capacity"));
        }
        (genome, runtime.checkpoint_brain(organism, &store)?)
    };
    let mut assets = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut assets, source.manifest_entries)?;
    let persistent_identity = OrganismId(if source.save_state.organism_id.raw() == 16_777_213 {
        16_777_212
    } else {
        16_777_213
    });
    let mut session = GpuAuthoritativeSession::new(backend, GpuSessionConsumerKind::Gameplay);
    let durable = store.clone_durable_founder(
        &mut session,
        &assets,
        &source.save_state,
        persistent_identity,
        seed,
        Tick::ZERO,
    )?;
    let learned = durable
        .durable_cognitive_state
        .ok_or_else(|| invalid("Checkpoint has no durable cognitive state"))?;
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
    let path = directory.join("breed.json");
    let file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    serde_json::to_writer(&file, &breed).map_err(|error| invalid(error.to_string()))?;
    file.sync_all()?;
    Ok(())
}

#[cfg(feature = "bevy-app")]
pub(crate) fn adult(record: &WorldOrganismRecord) -> bool {
    use alife_core::DevelopmentStage::{Adult, Elder};
    record.age_at(record.biochemistry().tick).is_ok_and(|age| {
        record
            .phenotype()
            .brain_genome
            .developmental_schedule
            .milestones
            .iter()
            .rev()
            .find(|milestone| milestone.begins_at <= age)
            .is_some_and(|milestone| matches!(milestone.stage, Adult | Elder))
    })
}

#[cfg(feature = "bevy-app")]
fn archived_checkpoint(
    runtime: &GpuLiveBrainRuntime,
    manifest_digest: Blake3Digest,
    directory: &Path,
) -> Result<(CreatureGenome, alife_runtime::GpuBrainCheckpointWrite), GameAppShellError> {
    let (library, run) = runtime
        .player_lineage_archive()
        .ok_or_else(|| invalid("Lineage archive unavailable"))?;
    let manifest = library.load_manifest(manifest_digest)?;
    let (genome, digest) = archived_genome(library, run, &manifest)
        .ok_or_else(|| invalid("No eligible learned checkpoint was retained"))?;
    let resolved = library.resolve_founder_cohort(
        "promoted-breed",
        runtime.world().seed(),
        &[alife_core::FounderSelection {
            source_manifest_digest: manifest_digest,
            mode: alife_core::FounderMode::MindStateClone {
                checkpoint_digest: digest,
            },
        }],
    )?;
    let source = resolved
        .founders
        .into_iter()
        .next()
        .and_then(|founder| founder.gpu_checkpoint)
        .ok_or_else(|| invalid("The archive has no durable GPU checkpoint"))?;
    if source.manifest_entries.len() != source.assets.len() {
        return Err(invalid("Archived checkpoint asset list is incomplete"));
    }
    for (entry, bytes) in source.manifest_entries.iter().zip(source.assets) {
        let path = directory.join(&entry.relative_path);
        fs::create_dir_all(
            path.parent()
                .ok_or_else(|| invalid("Invalid archived asset path"))?,
        )?;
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
    let ArchiveCheckpointDisposition::Stored(checkpoint) = &life.checkpoint else {
        return None;
    };
    if manifest.genetic.source_run_id != run
        || !supported_capacity_class_id(manifest.genetic.brain_class_id)
    {
        return None;
    }
    let genome = library.load_creature_genome(manifest).ok()?;
    let phenotype = genome.express().ok()?;
    let age = life
        .death_tick
        .raw()
        .checked_sub(manifest.genetic.birth_tick.raw())?;
    let stage = phenotype
        .brain_genome
        .developmental_schedule
        .milestones
        .iter()
        .rev()
        .find(|milestone| milestone.begins_at.raw() <= age)?
        .stage;
    matches!(
        stage,
        alife_core::DevelopmentStage::Adult | alife_core::DevelopmentStage::Elder
    )
    .then_some((genome, checkpoint.digest))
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

pub(crate) fn stage(
    staged: &mut StagedCanonicalNewGame,
    breed: &Breed,
) -> Result<(), GameAppShellError> {
    let tier = breed.brain_scale_tier()?;
    let phenotype = breed.genome.express()?;
    for (summary, receipt) in staged
        .save
        .creatures
        .iter_mut()
        .zip(&mut staged.receipt.founders)
    {
        let record = WorldOrganismRecord::newborn(
            summary.organism_id,
            receipt.world_entity_id,
            breed.genome.clone(),
            phenotype.clone(),
            Tick::ZERO,
        )
        .map_err(|error| invalid(error.to_string()))?;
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
    let breed_root = breed_path
        .parent()
        .ok_or_else(|| invalid("Missing breed directory"))?;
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
            .find(|resident| resident.organism_id == creature.organism_id)
            .and_then(|resident| resident.gpu_brain.as_ref())
            .and_then(|brain| brain.exact_cognitive_state.as_ref())
            .ok_or_else(|| invalid("New founder is missing its canonical birth state"))?;
        let mut exact = store.read_exact_cognitive_state(&newborn.assets, fresh)?;
        // The GPU clone owns the fresh graph and transient state. Keep the
        // durable predictor in that verified context, with structure still
        // bound to the cloned backend graph.
        exact.predictor = learned.predictor.clone();
        cloned.attach_exact_cognitive_state(&store, &exact)?;
        merge_gpu_checkpoint_manifest_entries(&mut save.assets, cloned.manifest_entries)?;
        checkpoints.push(cloned.save_state);
    }
    save.assets.validate_with_root(asset_root)?;
    let tier = breed.brain_scale_tier()?;
    GpuLiveBrainRuntime::restore_with_checkpoints(
        restore_backend,
        world,
        save.deterministic_seed,
        tier,
        &store,
        &save.assets,
        &checkpoints,
    )
}

fn copy_asset(from: &Path, to: &Path, relative: &str) -> Result<(), GameAppShellError> {
    let from = from.join(relative);
    let to = to.join(relative);
    if to.is_file() {
        return Ok(());
    }
    fs::create_dir_all(
        to.parent()
            .ok_or_else(|| invalid("Missing checkpoint directory"))?,
    )?;
    // Exclusive create prevents replacing a concurrently published immutable asset.
    let mut input = fs::File::open(from)?;
    match fs::OpenOptions::new().create_new(true).write(true).open(to) {
        Ok(mut output) => {
            std::io::copy(&mut input, &mut output)?;
            output.sync_all()?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

#[cfg(all(test, feature = "gpu-tests", feature = "bevy-app", debug_assertions))]
#[test]
fn promoted_adult_becomes_an_exact_healthy_founder_in_another_world() {
    use crate::{CanonicalNewGameLaunchRequest, NewGameFounderSelection};
    use alife_core::{ArchiveLearnedCapturePolicy, SensorProfile};
    use alife_gpu_backend::GpuRuntimeProfile;

    let root = std::env::temp_dir().join(format!(
        "alife-breed-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    fs::create_dir(&root).unwrap();
    let request = |seed, population, file| CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population,
        disable_age_death: false,
        save_path: root.join(file),
        asset_root: root.clone(),
        config: crate::new_game_lifecycle::gpu_new_game_config(seed),
        assets: AssetManifest::empty(),
    };
    let mut source = crate::stage_phase3_new_game(request(60731, 3, "source.json")).unwrap();
    source.world.prepare_island_family_capture().unwrap();
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let runtime = GpuLiveBrainRuntime::new_profiled_archived(
        backend,
        source.world,
        60731,
        BrainScaleTier::Nano512,
        SensorProfile::GroundedObjectSlotsV1,
        alife_archive::LineageLibraryConfig::profile_default(root.join("source-lineage")),
        "source-world",
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )
    .unwrap();
    let directory = root.join("breed");
    fs::create_dir(&directory).unwrap();
    let manifest_path = directory.join("breed.json");
    let mut app = bevy::prelude::App::new();
    app.insert_non_send_resource(crate::bevy_shell::ProductionGpuBrainRuntimeResource { runtime });
    crate::bevy_shell::enable_authoritative_worker_for_test(&mut app);
    crate::bevy_shell::run_authoritative_command(app.world_mut(), move |runtime| {
        assert_eq!(
            std::thread::current().name(),
            Some("alife-authoritative-tick")
        );
        promote(runtime, OrganismId(2), "Meadow Line", &directory, None)
    })
    .unwrap();
    let breed = read(&manifest_path).unwrap();
    assert_eq!(breed.name, "Meadow Line");
    drop(app);

    let target = crate::create_canonical_new_game_runtime_with_founder(
        request(60732, 1, "target.json"),
        NewGameFounderSelection::DurableLearnedFounder { manifest_path },
    )
    .unwrap();
    let restored = alife_world::PortableSaveFile::from_json_file(&target.save_path).unwrap();
    assert_eq!(restored, target.exact_save);
    assert_eq!(restored.world.tick, Tick::ZERO);
    assert_eq!(restored.creatures.len(), 1);
    assert_eq!(restored.creatures[0].genome_id, breed.genome.id);
    assert!(restored.creatures[0]
        .gpu_brain
        .as_ref()
        .unwrap()
        .exact_cognitive_state
        .is_some());
    drop(target);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(all(test, feature = "gpu-tests", feature = "bevy-app", debug_assertions))]
#[test]
fn promoted_standard2048_adult_founds_and_reloads_standard2048_world() {
    use crate::{CanonicalNewGameLaunchRequest, NewGameFounderSelection};
    use alife_core::{ArchiveLearnedCapturePolicy, BrainCapacityClass, SensorProfile};
    use alife_gpu_backend::GpuRuntimeProfile;

    let root = std::env::temp_dir().join(format!(
        "alife-breed-n2048-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    fs::create_dir(&root).unwrap();
    let request = |seed, population, file| CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population,
        disable_age_death: false,
        save_path: root.join(file),
        asset_root: root.clone(),
        config: crate::new_game_lifecycle::gpu_new_game_config_for_tier(
            seed,
            BrainScaleTier::Standard2048,
        ),
        assets: AssetManifest::empty(),
    };
    let mut source = crate::stage_phase3_new_game_with_founder(
        request(60831, 3, "source.json"),
        NewGameFounderSelection::BuiltinStandard2048,
    )
    .unwrap();
    assert_eq!(source.save.config.brain_class, BrainScaleTier::Standard2048);
    source.world.prepare_island_family_capture().unwrap();
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let runtime = GpuLiveBrainRuntime::new_profiled_archived(
        backend,
        source.world,
        60831,
        BrainScaleTier::Standard2048,
        SensorProfile::GroundedObjectSlotsV1,
        alife_archive::LineageLibraryConfig::profile_default(root.join("source-lineage")),
        "source-n2048-world",
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )
    .unwrap();
    let catalog = root.join("founder-breeds");
    let directory = catalog.join("breed-cinder");
    fs::create_dir_all(&directory).unwrap();
    let manifest_path = directory.join("breed.json");
    let mut app = bevy::prelude::App::new();
    app.insert_non_send_resource(crate::bevy_shell::ProductionGpuBrainRuntimeResource { runtime });
    crate::bevy_shell::enable_authoritative_worker_for_test(&mut app);
    crate::bevy_shell::run_authoritative_command(app.world_mut(), move |runtime| {
        assert_eq!(
            std::thread::current().name(),
            Some("alife-authoritative-tick")
        );
        promote(runtime, OrganismId(2), "Cinder Line", &directory, None)
    })
    .unwrap();
    let breed = read(&manifest_path).unwrap();
    assert_eq!(breed.name, "Cinder Line");
    assert_eq!(
        breed.brain_scale_tier().unwrap(),
        BrainScaleTier::Standard2048
    );
    assert_eq!(
        breed.checkpoint.capacity_class_id,
        BrainCapacityClass::N2048_ID
    );
    let catalog_choices = choices(&catalog);
    assert_eq!(catalog_choices.len(), 1);
    assert_eq!(catalog_choices[0].name, "Cinder Line");
    assert_eq!(catalog_choices[0].tier, BrainScaleTier::Standard2048);
    assert_eq!(catalog_choices[0].badge, "N2048");
    drop(app);

    let mut target = crate::create_canonical_new_game_runtime_with_founder(
        request(60832, 1, "target.json"),
        NewGameFounderSelection::DurableLearnedFounder { manifest_path },
    )
    .unwrap();
    let restored = alife_world::PortableSaveFile::from_json_file(&target.save_path).unwrap();
    assert_eq!(restored, target.exact_save);
    assert_eq!(restored.world.tick, Tick::ZERO);
    assert_eq!(restored.config.brain_class, BrainScaleTier::Standard2048);
    assert_eq!(restored.creatures.len(), 1);
    assert_eq!(
        restored.creatures[0].brain_class,
        BrainScaleTier::Standard2048
    );
    assert_eq!(restored.creatures[0].genome_id, breed.genome.id);
    let gpu_brain = restored.creatures[0].gpu_brain.as_ref().unwrap();
    assert_eq!(gpu_brain.capacity_class_id, BrainCapacityClass::N2048_ID);
    assert!(gpu_brain.exact_cognitive_state.is_some());
    target.runtime.tick().unwrap();
    assert_eq!(target.runtime.world().tick(), Tick::new(1));
    drop(target);
    fs::remove_dir_all(root).unwrap();
}
