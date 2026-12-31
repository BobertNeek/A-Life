#[cfg(feature = "gpu-runtime")]
use std::{collections::BTreeSet, path::Path};
use std::{fs, path::PathBuf};

#[cfg(feature = "gpu-runtime")]
use alife_archive::LineageLibraryConfig;
#[cfg(feature = "gpu-runtime")]
use alife_core::ArchiveLearnedCapturePolicy;
use alife_core::{BrainScaleTier, FoundationWeightAsset, PolicyBackend, SensorProfile};
#[cfg(feature = "gpu-runtime")]
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{
    create_canonical_new_game, AssetManifest, CanonicalNewGameConfig, CanonicalNewGameReceipt, HeadlessWorld,
    PortableSaveFile, RuntimeConfig,
};

use crate::GameAppShellError;
#[cfg(feature = "gpu-runtime")]
use crate::{GpuDurableSaveManifest, GpuLiveBrainRuntime};

#[derive(Debug, Clone)]
pub struct CanonicalNewGameLaunchRequest {
    pub world_seed: u64,
    pub population: u16,
    pub disable_age_death: bool,
    pub save_path: PathBuf,
    pub asset_root: PathBuf,
    pub config: RuntimeConfig,
    pub assets: AssetManifest,
}

#[cfg(feature = "gpu-runtime")]
pub fn gpu_new_game_config(seed: u64) -> RuntimeConfig {
    gpu_new_game_config_for_tier(seed, BrainScaleTier::Standard2048)
}

#[cfg(feature = "gpu-runtime")]
pub fn gpu_new_game_config_for_tier(seed: u64, tier: BrainScaleTier) -> RuntimeConfig {
    let mut config = RuntimeConfig::deterministic_default(seed, tier);
    config.features.gpu_backend_enabled = true;
    config
}

/// Explicit launch choice. New Game defaults to the certified `Standard2048`
/// (`R86`) germline across two chemistry-driven rival founding breeds sharing
/// the exact same trained brain. Loaded individuals always keep their saved genome.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum NewGameFounderSelection {
    #[default]
    CertifiedStandard2048,
    CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed),
    BuiltinNano512,
    BuiltinStandard2048,
    RenderBenchmarkNano512,
    #[cfg(feature = "gpu-runtime")]
    DurableLearnedFounder {
        manifest_path: PathBuf,
    },
    N2048Candidate {
        asset_path: PathBuf,
    },
}

impl NewGameFounderSelection {
    pub fn default_population(&self) -> u16 {
        match self {
            // One juvenile pair from each rival lineage.
            Self::CertifiedStandard2048 => 4,
            _ => alife_world::PHASE3_DEFAULT_POPULATION,
        }
    }

    pub fn parse(value: &str) -> crate::AppResult<Self> {
        match value {
            "certified-standard2048" | "certified-n2048" | "standard-n2048-r86" => Ok(Self::CertifiedStandard2048),
            "certified-hearthkin" => {
                Ok(Self::CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed::Hearthkin))
            }
            "certified-bramblekin" => {
                Ok(Self::CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed::Bramblekin))
            }
            "builtin-nano512" => Ok(Self::BuiltinNano512),
            "builtin-standard2048" | "builtin-n2048" => Ok(Self::BuiltinStandard2048),
            "render-benchmark-nano512" => Ok(Self::RenderBenchmarkNano512),
            #[cfg(feature = "gpu-runtime")]
            _ if value.strip_prefix("breed:").is_some_and(|path| !path.is_empty()) => {
                Ok(Self::DurableLearnedFounder { manifest_path: PathBuf::from(&value["breed:".len()..]) })
            }
            _ => value
                .strip_prefix("n2048:")
                .filter(|p| !p.is_empty())
                .map(|p| Self::N2048Candidate { asset_path: PathBuf::from(p) })
                .ok_or_else(|| GameAppShellError::frontend("unknown New Game founder selection")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StagedCanonicalNewGame {
    pub world: HeadlessWorld,
    pub save: PortableSaveFile,
    pub receipt: CanonicalNewGameReceipt,
    pub save_path: PathBuf,
    pub asset_root: PathBuf,
}

#[cfg(feature = "gpu-runtime")]
pub struct CanonicalNewGameLaunchResult {
    pub runtime: GpuLiveBrainRuntime,
    pub exact_save: PortableSaveFile,
    pub save_path: PathBuf,
    pub asset_root: PathBuf,
    pub receipt: CanonicalNewGameReceipt,
}

pub fn stage_phase3_new_game(request: CanonicalNewGameLaunchRequest) -> crate::AppResult<StagedCanonicalNewGame> {
    stage_phase3_new_game_with_founder(request, NewGameFounderSelection::default())
}

pub fn stage_phase3_new_game_with_founder(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
) -> crate::AppResult<StagedCanonicalNewGame> {
    Ok(stage_new_game(request, founder, false)?.game)
}

struct NewGameStage {
    game: StagedCanonicalNewGame,
    #[cfg_attr(not(feature = "gpu-runtime"), allow(dead_code))]
    sensor_profile: SensorProfile,
    #[cfg(feature = "gpu-runtime")]
    promotion: Option<(PathBuf, crate::founder_promotion::Breed)>,
}

fn stage_new_game(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
    rendered_cohort: bool,
) -> crate::AppResult<NewGameStage> {
    let benchmark = founder == NewGameFounderSelection::RenderBenchmarkNano512;
    validate_stage_request(&request, rendered_cohort, benchmark)?;

    let mut config = if rendered_cohort {
        CanonicalNewGameConfig::rendered_performance(request.world_seed, request.population)?
    } else {
        let pop = if benchmark { alife_world::PHASE3_DEFAULT_POPULATION } else { request.population };
        CanonicalNewGameConfig::phase3(request.world_seed, pop)?
    };
    #[cfg(feature = "gpu-runtime")]
    let mut promotion = None;
    let sensor_profile;
    let mut game = match founder {
        NewGameFounderSelection::CertifiedStandard2048 | NewGameFounderSelection::CertifiedStandard2048Breed(_) => {
            let germline = crate::certified_n2048_germline()?;
            let foundation =
                germline.compiler_inputs.n2048_candidate_asset().ok_or(alife_core::ContractError::PhenotypeCompile)?;
            config.brain_class = BrainScaleTier::Standard2048;
            config.sensor_profile = foundation.manifest().sensor_profile();
            sensor_profile = config.sensor_profile;
            let breeds = match founder {
                NewGameFounderSelection::CertifiedStandard2048 => alife_world::FoundingBreedPlan::RivalLineages,
                NewGameFounderSelection::CertifiedStandard2048Breed(breed) => {
                    alife_world::FoundingBreedPlan::Single(breed)
                }
                _ => unreachable!(),
            };
            alife_world::create_canonical_new_game_with_n2048_germline_and_breeds(
                &config,
                &germline.compiler_inputs,
                Some(&germline.donor_genome),
                Some(&germline.inherited_wiring),
                breeds,
                rendered_cohort,
            )?
        }
        NewGameFounderSelection::BuiltinNano512 => {
            config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
            sensor_profile = config.sensor_profile;
            let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(&config, &foundation)?
            } else {
                create_canonical_new_game(&config, &foundation)?
            }
        }
        NewGameFounderSelection::BuiltinStandard2048 => {
            config.brain_class = BrainScaleTier::Standard2048;
            config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
            sensor_profile = config.sensor_profile;
            let foundation = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(&config, &foundation)?
            } else {
                alife_world::create_canonical_new_game_builtin_n2048(&config, &foundation)?
            }
        }
        #[cfg(feature = "gpu-runtime")]
        NewGameFounderSelection::DurableLearnedFounder { manifest_path } => {
            let breed = crate::founder_promotion::read(&manifest_path)?;
            let tier = breed.brain_scale_tier()?;
            sensor_profile = breed.sensor_profile()?;
            config.sensor_profile = sensor_profile;
            promotion = Some((manifest_path, breed));
            config.brain_class = tier;
            match tier {
                BrainScaleTier::Nano512 => create_canonical_new_game(
                    &config,
                    &FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?,
                )?,
                BrainScaleTier::Standard2048 => {
                    let f = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
                    alife_world::create_canonical_new_game_builtin_n2048(&config, &f)?
                }
                _ => return Err(GameAppShellError::frontend("unsupported durable founder brain class")),
            }
        }
        NewGameFounderSelection::RenderBenchmarkNano512 => {
            sensor_profile = SensorProfile::GroundedObjectSlotsV1;
            alife_world::create_canonical_render_benchmark(request.world_seed)?
        }
        NewGameFounderSelection::N2048Candidate { ref asset_path } => {
            config.brain_class = BrainScaleTier::Standard2048;
            let asset = FoundationWeightAsset::decode_canonical(&fs::read(asset_path)?)?;
            config.sensor_profile = asset.manifest().sensor_profile();
            sensor_profile = config.sensor_profile;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(&config, &asset)?
            } else {
                alife_world::create_canonical_new_game_with_n2048_candidate(&config, &asset)?
            }
        }
    };

    #[cfg(debug_assertions)]
    let capture_clock = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR")
        .and_then(|_| std::env::var("ALIFE_GRAPHICS_CAPTURE_ISLAND_TICK").ok())
        .and_then(|v| v.parse::<u32>().ok());
    #[cfg(not(debug_assertions))]
    let capture_clock: Option<u32> = None;
    match capture_clock {
        Some(offset) => game.world.enable_island_v2_at_for_new_game(offset)?,
        None => game.world.enable_island_v2_for_new_game()?,
    }
    game.world.set_age_death_disabled_for_new_game(request.disable_age_death)?;
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
        if std::env::var("ALIFE_GRAPHICS_CAPTURE_FAMILY").as_deref() == Ok("generations") {
            game.prepare_island_generation_capture()?;
        } else {
            #[cfg(debug_assertions)]
            if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_FAMILY").is_some() {
                game.world.prepare_island_family_capture()?;
                if matches!(std::env::var("ALIFE_GRAPHICS_CAPTURE_MENU").as_deref(), Ok("kinship" | "play")) {
                    stage_review_family(&mut game)?;
                }
            }
        }
        #[cfg(debug_assertions)]
        if let Ok(pose) = std::env::var("ALIFE_GRAPHICS_CAPTURE_HEARTHLING") {
            stage_review_portrait(&mut game.world, &pose)?;
        }
    }
    let pop = usize::from(request.population);
    if game.world.organism_registry().len() != pop || game.creatures.len() != pop || game.receipt.founders.len() != pop
    {
        return Err(GameAppShellError::frontend(
            "canonical New Game population does not match the requested population",
        ));
    }

    for creature in &mut game.creatures {
        if let Some(record) = game.world.organism_registry().get(creature.organism_id) {
            let body = record.biochemistry();
            creature.genome_id = record.genome().id;
            creature.development_tick = body.development.last_update_tick;

            creature.mind.homeostasis = body.homeostasis;
        }
    }
    let mut runtime_config = request.config;
    runtime_config.brain_class = config.brain_class;
    let save = PortableSaveFile::from_headless_world(
        format!("phase3-new-game-{}", request.world_seed),
        &game.world,
        runtime_config,
        request.assets,
        game.creatures,
    )?;
    save.validate_with_asset_root(&request.asset_root)?;

    let staged = StagedCanonicalNewGame {
        world: game.world,
        save,
        receipt: game.receipt,
        save_path: request.save_path,
        asset_root: request.asset_root,
    };
    #[cfg(feature = "gpu-runtime")]
    let mut staged = staged;
    #[cfg(feature = "gpu-runtime")]
    if let Some((_, breed)) = &promotion {
        crate::founder_promotion::stage(&mut staged, breed)?;
    }
    Ok(NewGameStage {
        game: staged,
        sensor_profile,
        #[cfg(feature = "gpu-runtime")]
        promotion,
    })
}

#[cfg(debug_assertions)]
fn stage_review_portrait(world: &mut alife_world::HeadlessWorld, pose: &str) -> crate::AppResult<()> {
    let mut f = pose.split(',');
    let [x, z, yaw] =
        [f.next(), f.next(), f.next()].map(|s| s.and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()));
    let (Some(x), Some(z), Some(yaw)) = (x, z, yaw) else {
        return Err(GameAppShellError::frontend("Invalid Hearthling review pose"));
    };
    world.prepare_island_portrait_capture([x, z], yaw)?;
    Ok(())
}

#[cfg(debug_assertions)]
fn stage_review_family(game: &mut alife_world::CanonicalNewGame) -> crate::AppResult<()> {
    use alife_core::{CreatureGenome, OrganismId};
    use alife_world::WorldOrganismRecord;
    let reg = game.world.organism_registry();
    let get = |id| reg.get(OrganismId(id)).ok_or_else(|| GameAppShellError::frontend("review family is incomplete"));
    let baby = get(1)?;
    let child = CreatureGenome::reproduce(get(2)?.genome(), get(3)?.genome(), game.world.seed())?;
    let phenotype = child.express()?;
    let record = WorldOrganismRecord::newborn(
        baby.organism_id(),
        baby.world_entity_id(),
        child.clone(),
        phenotype,
        game.world.tick(),
    )
    .map_err(|e| GameAppShellError::frontend(e.to_string()))?;
    game.world.replace_organism_record_exact(record)?;
    let receipt = game
        .receipt
        .founders
        .iter_mut()
        .find(|f| f.organism_id == OrganismId(1))
        .ok_or_else(|| GameAppShellError::frontend("review family is missing its youngest member"))?;
    receipt.genome_id = child.id;
    receipt.lineage_id = child.lineage_id;
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
pub fn create_canonical_new_game_runtime(
    request: CanonicalNewGameLaunchRequest,
) -> crate::AppResult<CanonicalNewGameLaunchResult> {
    create_canonical_new_game_runtime_with_founder(request, NewGameFounderSelection::default())
}

#[cfg(feature = "gpu-runtime")]
pub fn create_canonical_new_game_runtime_with_founder(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
) -> crate::AppResult<CanonicalNewGameLaunchResult> {
    create_canonical_new_game_runtime_inner(request, founder, false, false)
}

#[cfg(feature = "gpu-runtime")]
pub fn create_rendered_performance_cohort_runtime(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
) -> crate::AppResult<CanonicalNewGameLaunchResult> {
    create_canonical_new_game_runtime_inner(request, founder, false, true)
}

#[cfg(feature = "gpu-tests")]
pub fn create_canonical_new_game_runtime_with_forced_late_failure_for_test(
    request: CanonicalNewGameLaunchRequest,
) -> crate::AppResult<CanonicalNewGameLaunchResult> {
    create_canonical_new_game_runtime_inner(request, NewGameFounderSelection::default(), true, false)
}

#[cfg(feature = "gpu-runtime")]
fn create_canonical_new_game_runtime_inner(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
    force_late_failure_for_test: bool,
    rendered_cohort: bool,
) -> crate::AppResult<CanonicalNewGameLaunchResult> {
    let mut profile = GpuRuntimeProfile::production_v1();
    if founder == NewGameFounderSelection::RenderBenchmarkNano512 {
        profile.growth_chunk_slots = 64;
    }
    let NewGameStage { game, sensor_profile, promotion } = stage_new_game(request, founder, rendered_cohort)?;
    admit_staged_new_game(game, sensor_profile, promotion, force_late_failure_for_test, || {
        GpuClosedLoopBackend::new_required(profile)
    })
}

#[cfg(feature = "gpu-runtime")]
pub fn admit_staged_new_game(
    staged: StagedCanonicalNewGame,
    sensor_profile: SensorProfile,
    promotion: Option<(std::path::PathBuf, crate::founder_promotion::Breed)>,
    force_late_failure_for_test: bool,
    create_backend: impl FnOnce() -> Result<GpuClosedLoopBackend, alife_core::ContractError>,
) -> crate::AppResult<CanonicalNewGameLaunchResult> {
    let brain_class = staged.save.config.brain_class;
    let staging_path = staging_save_path(&staged.save_path)?;
    let archive_root = lineage_archive_root(&staged.save_path)?;
    validate_new_game_destination_inner(&staged.save_path, Some(&staged.asset_root))?;

    let population = usize::from(staged.receipt.requested_population);
    let final_save_path = staged.save_path.clone();
    let asset_root = staged.asset_root.clone();
    let gpu_assets_before = NewGameGpuAssetSnapshot::capture(&asset_root)?;
    let mut final_created = false;
    let result = (|| {
        let backend =
            create_backend().map_err(|e| GameAppShellError::NeuralBackendUnavailable { message: e.to_string() })?;
        let promotion_backends = promotion
            .as_ref()
            .map(|_| Ok::<_, GameAppShellError>((backend.new_staging_like_live()?, backend.new_staging_like_live()?)))
            .transpose()?;
        let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
            backend,
            staged.world,
            staged.save.deterministic_seed,
            brain_class,
            sensor_profile,
            LineageLibraryConfig::profile_default(&archive_root),
            format!("phase3-new-game-{}", staged.save.deterministic_seed),
            ArchiveLearnedCapturePolicy::GeneticOnly,
        )?;
        let res = runtime.residency_summary();
        bail_if!(
            res.handle_count != population
                || res.resident_count != population
                || res.memory_sidecar_count != population
                || res.topology_sidecar_count != population
                || runtime.lineage_archive_manifest_count()? != Some(population as u64),
            GameAppShellError::frontend("canonical New Game did not admit every founder to complete GPU residency")
        );

        let mut base_save = staged.save;
        base_save.replace_headless_world_snapshot(runtime.world())?;
        base_save.validate_with_asset_root(&asset_root)?;
        if let (Some((breed_path, breed)), Some((clone_backend, restore_backend))) =
            (promotion.as_ref(), promotion_backends)
        {
            let world = runtime.world_snapshot();
            runtime.attach_durable_checkpoint_boundary(&staging_path, &asset_root, base_save.clone())?;
            let newborn = runtime.capture_portable_checkpoint()?;
            drop(runtime);
            runtime = crate::founder_promotion::restore(
                world,
                &mut base_save,
                &newborn,
                &asset_root,
                breed_path,
                breed,
                clone_backend,
                restore_backend,
            )?;
        }
        runtime.attach_durable_checkpoint_boundary(&staging_path, &asset_root, base_save)?;
        if promotion.is_some() {
            runtime.attach_lineage_archive(
                LineageLibraryConfig::profile_default(&archive_root),
                ArchiveLearnedCapturePolicy::GeneticOnly,
            )?;
        }
        let exact_save = runtime.capture_portable_checkpoint()?;
        if exact_save.creatures.len() != population || exact_save.creatures.iter().any(|c| c.gpu_brain.is_none()) {
            return Err(GameAppShellError::frontend(
                "canonical New Game exact checkpoint is missing a resident GPU brain",
            ));
        }
        // Capture validated the complete save. Publication validates it again
        // under the asset lease before writing any authority artifact.
        if GpuDurableSaveManifest::publish_snapshot(&staging_path, &asset_root, &exact_save)?.save != exact_save {
            return Err(GameAppShellError::frontend(
                "canonical New Game staging reload differs from the exact checkpoint",
            ));
        }
        fs::rename(&staging_path, &final_save_path)?;
        final_created = true;
        // Rebinding reopens the final path, validates the assets and journal,
        // and requires equality with this exact save before attaching it.
        runtime.rebind_durable_checkpoint_boundary(&final_save_path, &asset_root, &exact_save)?;
        bail_if!(
            force_late_failure_for_test,
            GameAppShellError::frontend("test-forced late canonical New Game failure")
        );
        Ok(CanonicalNewGameLaunchResult {
            runtime,
            exact_save,
            save_path: final_save_path.clone(),
            asset_root: asset_root.clone(),
            receipt: staged.receipt,
        })
    })();

    result.map_err(|error| {
        if let Err(rb) = rollback_new_game_artifacts(
            &staging_path,
            final_created.then_some(final_save_path.as_path()),
            &archive_root,
            &gpu_assets_before,
        ) {
            GameAppShellError::frontend(format!("canonical New Game failed: {error}; rollback failed: {rb}"))
        } else {
            error
        }
    })
}

fn validate_stage_request(
    request: &CanonicalNewGameLaunchRequest,
    rendered_cohort: bool,
    benchmark: bool,
) -> crate::AppResult<()> {
    let max_pop = if rendered_cohort {
        alife_world::RENDERED_PERFORMANCE_MAX_POPULATION
    } else {
        alife_world::PHASE3_MAX_POPULATION
    };
    bail_if!(
        benchmark && request.population != 50,
        GameAppShellError::frontend("renderer benchmark requires 50 creatures")
    );
    if !benchmark && !(alife_world::PHASE3_MIN_POPULATION..=max_pop).contains(&request.population) {
        return Err(GameAppShellError::frontend(format!(
            "New Game requires {} to {} creatures; requested {}",
            alife_world::PHASE3_MIN_POPULATION,
            max_pop,
            request.population,
        )));
    }
    request.config.validate()?;
    if request.save_path.as_os_str().is_empty() || request.asset_root.as_os_str().is_empty() {
        return Err(GameAppShellError::frontend("save path and asset root are required"));
    }
    if request.save_path.try_exists()? {
        return Err(GameAppShellError::frontend("canonical New Game refuses to replace an existing save"));
    }
    if request.config.deterministic_seed != request.world_seed
        || !matches!(request.config.brain_class, BrainScaleTier::Nano512 | BrainScaleTier::Standard2048)
        || request.config.brain_policy.policy != PolicyBackend::NeuralClosedLoopGpu
        || !request.config.features.gpu_backend_enabled
        || request.config.features.school_enabled
        || request.config.school.teacher_enabled
    {
        return Err(GameAppShellError::frontend(
            "canonical New Game requires matching Nano512 or Standard2048 GPU-only runtime configuration",
        ));
    }
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
pub fn validate_new_game_destination(save_path: &Path) -> crate::AppResult<()> {
    validate_new_game_destination_inner(save_path, None)
}

#[cfg(feature = "gpu-runtime")]
fn validate_new_game_destination_inner(save_path: &Path, admitted_asset_root: Option<&Path>) -> crate::AppResult<()> {
    bail_if!(
        save_path.try_exists()?,
        GameAppShellError::frontend("canonical New Game refuses to replace an existing save")
    );
    if staging_save_path(save_path)?.try_exists()? || lineage_archive_root(save_path)?.try_exists()? {
        return Err(GameAppShellError::frontend("canonical New Game staging or lineage target already exists"));
    }
    if let Ok(owned) = alife_runtime::owned_world_asset_root(save_path) {
        bail_if!(
            admitted_asset_root
                .is_none_or(|active| !crate::production_voxel_frontend::same_path_identity(&owned, active))
                && owned.try_exists()?,
            GameAppShellError::frontend("canonical New Game owned asset store already exists")
        );
    }
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
fn staging_save_path(save_path: &Path) -> crate::AppResult<PathBuf> {
    let name = save_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| GameAppShellError::frontend("canonical New Game save path requires a UTF-8 file name"))?;
    Ok(save_path.with_file_name(format!(".{name}.phase3-staging")))
}

#[cfg(feature = "gpu-runtime")]
pub fn lineage_archive_root(save_path: &Path) -> crate::AppResult<PathBuf> {
    let parent = save_path
        .parent()
        .ok_or_else(|| GameAppShellError::frontend("canonical New Game save path requires a parent"))?;
    let stem = save_path
        .file_stem()
        .and_then(|n| n.to_str())
        .ok_or_else(|| GameAppShellError::frontend("canonical New Game save path requires a UTF-8 stem"))?;
    Ok(parent.join(format!(".{stem}.lineage")))
}

#[cfg(feature = "gpu-runtime")]
struct NewGameGpuAssetSnapshot {
    gpu_root: PathBuf,
    root_existed: bool,
    existing_paths: BTreeSet<PathBuf>,
}

#[cfg(feature = "gpu-runtime")]
impl NewGameGpuAssetSnapshot {
    fn capture(asset_root: &Path) -> crate::AppResult<Self> {
        let gpu_root = fs::canonicalize(asset_root)?.join("gpu-brain");
        let root_existed = gpu_root.exists();
        let existing_paths = collect_tree_paths(&gpu_root)?;
        Ok(Self { gpu_root, root_existed, existing_paths })
    }

    fn rollback(&self) -> crate::AppResult<()> {
        if !self.gpu_root.exists() {
            return Ok(());
        }
        if !self.root_existed {
            return Ok(fs::remove_dir_all(&self.gpu_root)?);
        }
        let mut created: Vec<_> =
            collect_tree_paths(&self.gpu_root)?.difference(&self.existing_paths).cloned().collect();
        created.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
        for path in created {
            let m = fs::symlink_metadata(&path)?;
            if m.is_dir() && !m.file_type().is_symlink() {
                fs::remove_dir(&path)?;
            } else {
                fs::remove_file(&path)?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "gpu-runtime")]
fn collect_tree_paths(root: &Path) -> crate::AppResult<BTreeSet<PathBuf>> {
    let mut paths = BTreeSet::new();
    if !root.exists() {
        return Ok(paths);
    }
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            paths.insert(path.clone());
            let ft = entry.file_type()?;
            if ft.is_dir() && !ft.is_symlink() {
                pending.push(path);
            }
        }
    }
    Ok(paths)
}

#[cfg(feature = "gpu-runtime")]
fn rollback_new_game_artifacts(
    staging_path: &Path,
    final_save_path: Option<&Path>,
    archive_root: &Path,
    gpu_assets: &NewGameGpuAssetSnapshot,
) -> crate::AppResult<()> {
    let mut failures = Vec::new();
    for path in [Some(staging_path), final_save_path].into_iter().flatten() {
        if let Err(e) = remove_transaction_path(path, false) {
            failures.push(e.to_string());
        }
    }
    if let Err(e) = remove_transaction_path(archive_root, true) {
        failures.push(e.to_string());
    }
    if let Err(e) = gpu_assets.rollback() {
        failures.push(e.to_string());
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(GameAppShellError::frontend(failures.join("; ")))
    }
}

#[cfg(feature = "gpu-runtime")]
fn remove_transaction_path(path: &Path, expect_dir: bool) -> crate::AppResult<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => fs::remove_file(path)?,
        Ok(m) if expect_dir && m.is_dir() => fs::remove_dir_all(path)?,
        Ok(m) if !expect_dir && m.is_file() => fs::remove_file(path)?,
        Ok(_) => {
            return Err(GameAppShellError::frontend(if expect_dir {
                "New Game lineage rollback target is not a directory"
            } else {
                "New Game manifest rollback target is not a file"
            }));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

#[cfg(all(test, feature = "gpu-tests"))]
mod tests {
    use super::*;

    fn test_backend() -> alife_core::ContractResult<GpuClosedLoopBackend> {
        let profile = GpuRuntimeProfile::production_v1();
        if std::env::var_os("ALIFE_TEST_PHYSICAL_GPU").is_some() {
            GpuClosedLoopBackend::new_required(profile)
        } else {
            GpuClosedLoopBackend::new_software_vulkan_runtime_test(profile)
        }
    }

    #[test]
    fn new_game_checkpoint_matches_repeated_live_projection_and_reopen() {
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(root) = std::env::var_os("ALIFE_TEST_REOPEN_ISLAND") {
            let root = Path::new(&root);
            let mut cfg = crate::AppShellLaunchConfig::from_p34_fixture_root(root)
                .with_brain_policy(PolicyBackend::NeuralClosedLoopGpu);
            cfg.save_path = root.join("island.json");
            cfg.asset_root = alife_runtime::resolve_save_asset_root(&cfg.save_path, root);
            let mut runtime = GpuLiveBrainRuntime::from_p34_launch(test_backend().unwrap(), &cfg).unwrap();
            let state = fingerprint(&mut runtime);
            runtime.tick().unwrap();
            fs::write(root.join("reopened"), state).unwrap();
            return;
        }
        verify_restart(NewGameFounderSelection::CertifiedStandard2048, BrainScaleTier::Standard2048);
        verify_restart(NewGameFounderSelection::BuiltinNano512, BrainScaleTier::Nano512);
    }

    fn verify_restart(founder: NewGameFounderSelection, tier: BrainScaleTier) {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let save_path = root.join("island.json");
        let owned =
            alife_runtime::initialize_owned_world_asset_root(&save_path, root, &AssetManifest::empty()).unwrap();
        let NewGameStage { mut game, sensor_profile, promotion } = stage_new_game(
            CanonicalNewGameLaunchRequest {
                world_seed: 21419,
                population: 4,
                disable_age_death: true,
                save_path,
                asset_root: owned.clone(),
                config: gpu_new_game_config_for_tier(21419, tier),
                assets: AssetManifest::empty(),
            },
            founder,
            false,
        )
        .unwrap();
        assert_eq!(game.save.config.brain_class, tier);
        let mut expected = game.save.clone();
        game.save.world.disable_age_death = false;
        let launch = admit_staged_new_game(game, sensor_profile, promotion, false, test_backend).unwrap();
        let live = launch.runtime.world_snapshot();
        expected.replace_headless_world_snapshot(&live).unwrap();
        expected.validate_with_asset_root(&owned).unwrap();
        assert!(expected.world.disable_age_death && launch.exact_save.world == expected.world);
        assert_eq!(launch.exact_save.creatures.len(), 4);
        assert!(launch
            .exact_save
            .creatures
            .iter()
            .all(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some())));
        let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(&launch.save_path, &owned).unwrap();
        assert!(manifest.published_journal_len(&loaded).unwrap() == 0 && loaded.save == launch.exact_save);
        assert!(!staging_save_path(&launch.save_path).unwrap().exists());

        #[cfg(feature = "production-voxel-frontend")]
        {
            use std::{
                sync::Arc,
                time::{Duration, Instant},
            };
            let mut runtime = launch.runtime;
            runtime.tick().unwrap();
            runtime.tick().unwrap();
            let village = runtime.world().village_snapshot();
            let piece = |kind: &str| village.pieces.iter().find(|(_, p)| p.kind == kind).map(|(&id, _)| id).unwrap();
            let mut blueprint = ferracotta_core::CreatureBlueprint::preset_kilnivore();
            blueprint.auto_generate_variants();
            blueprint.name = "Reopen test".into();
            let form = Arc::new(blueprint);
            runtime.set_studio_drafts(vec![form.clone()]);
            let ball = runtime.create_studio_ball(piece("studio"), form).unwrap();
            assert!(runtime.load_station_ball(ball, piece("egg_incubator_cradle")));
            let animal = runtime.world().organism_registry().iter().next().unwrap().world_entity_id();
            runtime.rename_player_creature(animal, "Clover").unwrap();
            runtime.begin_player_hold(animal).unwrap();
            let expected = fingerprint(&mut runtime);
            runtime.request_manual_checkpoint(launch.save_path.clone()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(90);
            while !matches!(runtime.manual_checkpoint_status(), crate::GpuManualCheckpointStatus::Complete { .. }) {
                assert!(Instant::now() < deadline, "{:?}", runtime.manual_checkpoint_status());
                runtime.poll_persistence_for_shutdown_for_test().unwrap();
                std::thread::sleep(Duration::from_millis(2));
            }
            drop(runtime);
            let cfg = crate::AppShellLaunchConfig::from_p34_fixture_root(root);
            fs::write(cfg.config_path, serde_json::to_vec(&launch.exact_save.config).unwrap()).unwrap();
            fs::write(cfg.asset_manifest_path, serde_json::to_vec(&AssetManifest::empty()).unwrap()).unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env("ALIFE_TEST_REOPEN_ISLAND", root)
                .status()
                .unwrap();
            assert!(status.success());
            assert_eq!(fs::read(root.join("reopened")).unwrap(), expected);
        }
    }

    #[cfg(feature = "production-voxel-frontend")]
    fn fingerprint(runtime: &mut GpuLiveBrainRuntime) -> Vec<u8> {
        let world = runtime.world();
        let held = world.player_held_object().unwrap();
        assert_eq!(world.entity(held).unwrap().label, "Clover");
        let state = world.island_dressing_state().unwrap();
        let draft = &state.studio_drafts[0];
        assert_eq!(draft.name, "Reopen test");
        assert!(state
            .eggs
            .iter()
            .any(|(&id, egg)| world.ball_at_kiln(alife_core::WorldEntityId(id)) && egg.form.as_ref() == Some(draft)));
        let mut ids: Vec<_> = world.organism_registry().iter().map(|r| r.organism_id()).collect();
        assert_eq!(ids.len(), 4);
        // HashMap iteration order changes across processes.
        ids.sort_unstable_by_key(|id| id.raw());
        let mut hasher = blake3::Hasher::new();
        hasher.update(&serde_json::to_vec(&(held, draft, world.canonical_signature_digest().unwrap())).unwrap());
        for id in ids {
            hasher.update(&id.raw().to_le_bytes());
            for bank in [
                runtime.active_fast_weights_for_test(id).unwrap(),
                runtime.active_lifetime_weights_for_test(id).unwrap(),
            ] {
                assert!(!bank.is_empty());
                hasher.update(&bank.len().to_le_bytes());
                for w in bank {
                    hasher.update(&w.to_le_bytes());
                }
            }
        }
        hasher.finalize().as_bytes().to_vec()
    }
}

#[cfg(test)]
mod cpu_sensory_profile_tests {
    use super::*;
    use alife_core::{
        BrainCapacityClass, DevelopmentState, N512FounderFoundationProjection, NormalizedScalar, PhenotypeCompiler,
        PhenotypeCompilerInputs, SensorEncoderSourceGroup, Tick,
    };

    fn request_for(seed: u64, population: u16, tier: BrainScaleTier) -> CanonicalNewGameLaunchRequest {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("alife-cpu-profile-{}-{seed}-{nonce}", std::process::id()));
        let mut config = RuntimeConfig::deterministic_default(seed, tier);
        config.features.gpu_backend_enabled = true;
        CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population,
            disable_age_death: false,
            save_path: root.join("world.json"),
            asset_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            config,
            assets: AssetManifest::empty(),
        }
    }

    fn roundtrip_world(save: &PortableSaveFile) -> HeadlessWorld {
        PortableSaveFile::from_json_str(&serde_json::to_string(save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap()
    }

    #[test]
    fn fresh_builtin_island_founders_select_grounded_terrain_vision_and_compile_restorably() {
        let n512 = stage_new_game(
            request_for(240_901, 2, BrainScaleTier::Nano512),
            NewGameFounderSelection::BuiltinNano512,
            false,
        )
        .unwrap();
        assert_eq!(
            (n512.sensor_profile, n512.game.save.config.brain_class),
            (SensorProfile::GroundedTerrainVisionV1, BrainScaleTier::Nano512)
        );
        let f512 = FoundationWeightAsset::builtin_nano512_v1(n512.sensor_profile).unwrap();
        for rec in roundtrip_world(&n512.game.save).organism_registry().iter() {
            let proj = N512FounderFoundationProjection::compile(rec.phenotype(), n512.sensor_profile, &f512).unwrap();
            let p = PhenotypeCompiler::compile_validated(&proj.compiler_inputs().unwrap(), &BrainCapacityClass::n512())
                .unwrap();
            assert_eq!(p, *proj.compiled_phenotype());
            assert_eq!(p.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
            assert!(p
                .sensor_encoder()
                .assignments()
                .iter()
                .any(|a| a.source_group() == SensorEncoderSourceGroup::SensoryChannel && a.source_index() == 0));
        }

        let n2048 = stage_new_game(
            request_for(240_902, 2, BrainScaleTier::Standard2048),
            NewGameFounderSelection::BuiltinStandard2048,
            false,
        )
        .unwrap();
        assert_eq!(
            (n2048.sensor_profile, n2048.game.save.config.brain_class),
            (SensorProfile::GroundedTerrainVisionV1, BrainScaleTier::Standard2048)
        );
        let f2048 = FoundationWeightAsset::builtin_n2048_v1(n2048.sensor_profile).unwrap();
        for rec in roundtrip_world(&n2048.game.save).organism_registry().iter() {
            assert!(rec.genome().n2048_foundation_candidate.is_none());
            let g = rec.phenotype().brain_genome.clone();
            let dev = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
            let p = PhenotypeCompiler::compile_from_foundation_asset(
                &g,
                &BrainCapacityClass::n2048(),
                &dev,
                n2048.sensor_profile,
                &f2048,
            )
            .unwrap();
            let inputs = PhenotypeCompilerInputs::try_new_with_foundation_selection(
                g,
                &BrainCapacityClass::n2048(),
                dev,
                n2048.sensor_profile,
                p.foundation_abi().clone(),
            )
            .unwrap();
            assert_eq!(PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap(), p);
            assert!(
                p.sensor_profile() == SensorProfile::GroundedTerrainVisionV1
                    && p.sensor_encoder()
                        .assignments()
                        .iter()
                        .any(|a| a.source_group() == SensorEncoderSourceGroup::HeardLanguage)
            );
        }

        let cohort = stage_new_game(
            request_for(240_903, 10, BrainScaleTier::Standard2048),
            NewGameFounderSelection::BuiltinStandard2048,
            true,
        )
        .unwrap();
        assert!(
            cohort.sensor_profile == SensorProfile::GroundedTerrainVisionV1
                && cohort
                    .game
                    .world
                    .organism_registry()
                    .iter()
                    .all(|r| r.genome().n2048_foundation_candidate.is_none())
        );
    }

    #[test]
    fn default_new_game_stages_certified_r86_standard2048_rival_breeds_and_rendered_cohort() {
        assert_eq!(NewGameFounderSelection::default(), NewGameFounderSelection::CertifiedStandard2048);
        let stage = stage_new_game(
            request_for(240_910, 4, BrainScaleTier::Standard2048),
            NewGameFounderSelection::default(),
            false,
        )
        .unwrap();
        assert_eq!(stage.game.save.config.brain_class, BrainScaleTier::Standard2048);
        let world = roundtrip_world(&stage.game.save);
        let mut recs: Vec<_> = world.organism_registry().iter().collect();
        recs.sort_by_key(|r| r.organism_id().raw());
        assert_eq!(recs.len(), 4);
        let weights = recs[0].genome().n2048_foundation_candidate.as_ref().unwrap().weights();
        assert_eq!(weights.len(), 32_768);
        for rec in &recs {
            assert_eq!(rec.genome().n2048_foundation_candidate.as_ref().unwrap().weights(), weights);
            assert_eq!(rec.genome().brain.construction.n2048_germline_branches, Some(512));
        }
        assert_eq!(
            recs[0].phenotype().kin_scent,
            Some(alife_world::FoundingChemistryBreed::Hearthkin.kin_scent_signature())
        );
        assert_eq!(
            recs[2].phenotype().kin_scent,
            Some(alife_world::FoundingChemistryBreed::Bramblekin.kin_scent_signature())
        );
        let cohort = stage_new_game(
            request_for(240_911, 50, BrainScaleTier::Standard2048),
            NewGameFounderSelection::CertifiedStandard2048,
            true,
        )
        .unwrap();
        assert_eq!(cohort.game.save.creatures.len(), 50);
    }
}
