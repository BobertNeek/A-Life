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
pub(crate) fn gpu_new_game_config(seed: u64) -> RuntimeConfig {
    gpu_new_game_config_for_tier(seed, BrainScaleTier::Standard2048)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn gpu_new_game_config_for_tier(seed: u64, tier: BrainScaleTier) -> RuntimeConfig {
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
    ScaledChoiceNociceptiveV1,
    #[cfg(feature = "gpu-runtime")]
    DurableLearnedFounder {
        manifest_path: PathBuf,
    },
    N2048Candidate {
        asset_path: PathBuf,
    },
    N2048ExperimentalCandidate {
        asset_path: PathBuf,
    },
}

impl NewGameFounderSelection {
    pub(crate) fn default_population(&self) -> u16 {
        match self {
            // One juvenile pair from each rival lineage.
            Self::CertifiedStandard2048 => 4,
            _ => alife_world::PHASE3_DEFAULT_POPULATION,
        }
    }

    pub fn parse(value: &str) -> Result<Self, GameAppShellError> {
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
            "scaled-choice-nociceptive-v1" => Ok(Self::ScaledChoiceNociceptiveV1),
            #[cfg(feature = "gpu-runtime")]
            _ if value.strip_prefix("breed:").is_some_and(|path| !path.is_empty()) => {
                Ok(Self::DurableLearnedFounder { manifest_path: PathBuf::from(&value["breed:".len()..]) })
            }
            _ => value
                .strip_prefix("n2048-experimental:")
                .filter(|p| !p.is_empty())
                .map(|p| Self::N2048ExperimentalCandidate { asset_path: PathBuf::from(p) })
                .or_else(|| {
                    value
                        .strip_prefix("n2048:")
                        .filter(|p| !p.is_empty())
                        .map(|p| Self::N2048Candidate { asset_path: PathBuf::from(p) })
                })
                .ok_or_else(|| invalid_launch("unknown New Game founder selection")),
        }
    }
}

fn scaled_choice_candidate() -> Result<alife_core::Nano512ActionCreditCandidateV2, GameAppShellError> {
    let asset = FoundationWeightAsset::decode_canonical(include_bytes!(
        "../../../assets/founders/scaled-choice-nociceptive-v1/candidate.alife-foundation"
    ))?;
    if asset.digest().bytes()
        != &[
            104, 116, 104, 6, 37, 197, 185, 216, 126, 151, 243, 186, 126, 206, 183, 220, 47, 7, 179, 138, 47, 30, 187,
            63, 130, 249, 2, 104, 54, 17, 237, 82,
        ]
    {
        return Err(invalid_launch("bundled founder candidate digest mismatch"));
    }
    Ok(alife_core::Nano512ActionCreditCandidateV2::new(
        &asset,
        alife_core::ActionCandidateCreditProfileV1::SignedChoiceReadouts,
    )?)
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

pub fn stage_phase3_new_game(
    request: CanonicalNewGameLaunchRequest,
) -> Result<StagedCanonicalNewGame, GameAppShellError> {
    stage_phase3_new_game_with_founder(request, NewGameFounderSelection::default())
}

pub fn stage_phase3_new_game_with_founder(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
) -> Result<StagedCanonicalNewGame, GameAppShellError> {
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
) -> Result<NewGameStage, GameAppShellError> {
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
            let foundation = germline
                .compiler_inputs
                .n2048_candidate_asset()
                .ok_or(alife_core::ScaffoldContractError::PhenotypeCompile)?;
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
                alife_world::create_canonical_rendered_performance_cohort(&config, &foundation, None)?
            } else {
                create_canonical_new_game(&config, &foundation)?
            }
        }
        NewGameFounderSelection::ScaledChoiceNociceptiveV1 => {
            let candidate = scaled_choice_candidate()?;
            config.sensor_profile = candidate.source().sensor_profile();
            sensor_profile = config.sensor_profile;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(
                    &config,
                    &FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?,
                    Some(&candidate),
                )?
            } else {
                alife_world::create_canonical_new_game_with_nociceptive_candidate(&config, &candidate)?
            }
        }
        NewGameFounderSelection::BuiltinStandard2048 => {
            config.brain_class = BrainScaleTier::Standard2048;
            config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
            sensor_profile = config.sensor_profile;
            let foundation = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(&config, &foundation, None)?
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
                _ => return Err(invalid_launch("unsupported durable founder brain class")),
            }
        }
        NewGameFounderSelection::RenderBenchmarkNano512 => {
            sensor_profile = SensorProfile::GroundedObjectSlotsV1;
            alife_world::create_canonical_render_benchmark(request.world_seed)?
        }
        NewGameFounderSelection::N2048Candidate { ref asset_path }
        | NewGameFounderSelection::N2048ExperimentalCandidate { ref asset_path } => {
            config.brain_class = BrainScaleTier::Standard2048;
            let asset = FoundationWeightAsset::decode_canonical(&fs::read(asset_path)?)?;
            config.sensor_profile = asset.manifest().sensor_profile();
            sensor_profile = config.sensor_profile;
            let experimental = matches!(founder, NewGameFounderSelection::N2048ExperimentalCandidate { .. });
            if rendered_cohort {
                if experimental != asset.is_n2048_experimental_graph() {
                    return Err(alife_core::ScaffoldContractError::PhenotypeCompile.into());
                }
                alife_world::create_canonical_rendered_performance_cohort(&config, &asset, None)?
            } else if experimental {
                alife_world::create_canonical_new_game_with_n2048_experimental_candidate(&config, &asset)?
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
        return Err(invalid_launch("canonical New Game population does not match the requested population"));
    }

    for creature in &mut game.creatures {
        if let Some(record) = game.world.organism_registry().get(creature.organism_id) {
            let body = record.biochemistry();
            creature.genome_id = record.genome().id;
            creature.development_tick = body.development.last_update_tick;
            creature.mind.tick = body.tick;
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
fn stage_review_portrait(world: &mut alife_world::HeadlessWorld, pose: &str) -> Result<(), GameAppShellError> {
    let mut f = pose.split(',');
    let [x, z, yaw] =
        [f.next(), f.next(), f.next()].map(|s| s.and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()));
    let (Some(x), Some(z), Some(yaw)) = (x, z, yaw) else {
        return Err(invalid_launch("Invalid Hearthling review pose"));
    };
    world.prepare_island_portrait_capture([x, z], yaw)?;
    Ok(())
}

#[cfg(debug_assertions)]
fn stage_review_family(game: &mut alife_world::CanonicalNewGame) -> Result<(), GameAppShellError> {
    use alife_core::{CreatureGenome, OrganismId};
    use alife_world::WorldOrganismRecord;
    let reg = game.world.organism_registry();
    let get = |id| reg.get(OrganismId(id)).ok_or_else(|| invalid_launch("review family is incomplete"));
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
    .map_err(|e| invalid_launch(&e.to_string()))?;
    game.world.replace_organism_record_exact(record)?;
    let receipt = game
        .receipt
        .founders
        .iter_mut()
        .find(|f| f.organism_id == OrganismId(1))
        .ok_or_else(|| invalid_launch("review family is missing its youngest member"))?;
    receipt.genome_id = child.id;
    receipt.lineage_id = child.lineage_id;
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
pub fn create_canonical_new_game_runtime(
    request: CanonicalNewGameLaunchRequest,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    create_canonical_new_game_runtime_with_founder(request, NewGameFounderSelection::default())
}

#[cfg(feature = "gpu-runtime")]
pub fn create_canonical_new_game_runtime_with_founder(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    create_canonical_new_game_runtime_inner(request, founder, false, false)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn create_rendered_performance_cohort_runtime(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    create_canonical_new_game_runtime_inner(request, founder, false, true)
}

#[cfg(feature = "gpu-tests")]
pub fn create_canonical_new_game_runtime_with_forced_late_failure_for_test(
    request: CanonicalNewGameLaunchRequest,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    create_canonical_new_game_runtime_inner(request, NewGameFounderSelection::default(), true, false)
}

#[cfg(feature = "gpu-runtime")]
fn create_canonical_new_game_runtime_inner(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
    force_late_failure_for_test: bool,
    rendered_cohort: bool,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    let mut profile = GpuRuntimeProfile::production_v1();
    if founder == NewGameFounderSelection::RenderBenchmarkNano512 {
        profile.growth_chunk_slots = 64;
    }
    create_canonical_new_game_runtime_using_backend(
        request,
        founder,
        force_late_failure_for_test,
        rendered_cohort,
        || GpuClosedLoopBackend::new_required(profile),
    )
}

#[cfg(all(test, feature = "gpu-tests"))]
pub(crate) fn create_canonical_new_game_software_runtime_test(
    request: CanonicalNewGameLaunchRequest,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    create_canonical_new_game_runtime_using_backend(request, NewGameFounderSelection::default(), false, false, || {
        GpuClosedLoopBackend::new_software_vulkan_runtime_test(GpuRuntimeProfile::production_v1())
    })
}

#[cfg(feature = "gpu-runtime")]
fn create_canonical_new_game_runtime_using_backend(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
    force_late_failure_for_test: bool,
    rendered_cohort: bool,
    create_backend: impl FnOnce() -> Result<GpuClosedLoopBackend, alife_core::ScaffoldContractError>,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    // Use the same validated founder manifest for staging and GPU restoration.
    let NewGameStage { game, sensor_profile, promotion } = stage_new_game(request, founder, rendered_cohort)?;
    admit_staged_new_game(game, sensor_profile, promotion, force_late_failure_for_test, create_backend)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn admit_staged_new_game(
    staged: StagedCanonicalNewGame,
    sensor_profile: SensorProfile,
    promotion: Option<(std::path::PathBuf, crate::founder_promotion::Breed)>,
    force_late_failure_for_test: bool,
    create_backend: impl FnOnce() -> Result<GpuClosedLoopBackend, alife_core::ScaffoldContractError>,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    let brain_class = staged.save.config.brain_class;
    let staging_path = staging_save_path(&staged.save_path)?;
    let archive_root = lineage_archive_root(&staged.save_path)?;
    validate_new_game_destination_for_asset_root(&staged.save_path, &staged.asset_root)?;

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
        if res.handle_count != population
            || res.resident_count != population
            || res.memory_sidecar_count != population
            || res.topology_sidecar_count != population
            || runtime.lineage_archive_manifest_count()? != Some(population as u64)
        {
            return Err(invalid_launch("canonical New Game did not admit every founder to complete GPU residency"));
        }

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
            return Err(invalid_launch("canonical New Game exact checkpoint is missing a resident GPU brain"));
        }
        // Capture validated the complete save. Publication validates it again
        // under the asset lease before writing any authority artifact.
        if GpuDurableSaveManifest::publish_snapshot(&staging_path, &asset_root, &exact_save)?.save != exact_save {
            return Err(invalid_launch("canonical New Game staging reload differs from the exact checkpoint"));
        }
        fs::rename(&staging_path, &final_save_path)?;
        final_created = true;
        // Rebinding reopens the final path, validates the assets and journal,
        // and requires equality with this exact save before attaching it.
        runtime.rebind_durable_checkpoint_boundary(&final_save_path, &asset_root, &exact_save)?;
        if force_late_failure_for_test {
            return Err(invalid_launch("test-forced late canonical New Game failure"));
        }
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
            invalid_launch(&format!("canonical New Game failed: {error}; rollback failed: {rb}"))
        } else {
            error
        }
    })
}

fn validate_stage_request(
    request: &CanonicalNewGameLaunchRequest,
    rendered_cohort: bool,
    benchmark: bool,
) -> Result<(), GameAppShellError> {
    let max_pop = if rendered_cohort {
        alife_world::RENDERED_PERFORMANCE_MAX_POPULATION
    } else {
        alife_world::PHASE3_MAX_POPULATION
    };
    if benchmark && request.population != 50 {
        return Err(invalid_launch("renderer benchmark requires 50 creatures"));
    }
    if !benchmark && !(alife_world::PHASE3_MIN_POPULATION..=max_pop).contains(&request.population) {
        return Err(invalid_launch(&format!(
            "New Game requires {} to {} creatures; requested {}",
            alife_world::PHASE3_MIN_POPULATION,
            max_pop,
            request.population,
        )));
    }
    request.config.validate()?;
    if request.save_path.as_os_str().is_empty() || request.asset_root.as_os_str().is_empty() {
        return Err(invalid_launch("save path and asset root are required"));
    }
    if request.save_path.try_exists()? {
        return Err(invalid_launch("canonical New Game refuses to replace an existing save"));
    }
    if request.config.deterministic_seed != request.world_seed
        || !matches!(request.config.brain_class, BrainScaleTier::Nano512 | BrainScaleTier::Standard2048)
        || request.config.brain_policy.policy != PolicyBackend::NeuralClosedLoopGpu
        || !request.config.features.gpu_backend_enabled
        || request.config.features.school_enabled
        || request.config.school.teacher_enabled
    {
        return Err(invalid_launch(
            "canonical New Game requires matching Nano512 or Standard2048 GPU-only runtime configuration",
        ));
    }
    Ok(())
}

fn invalid_launch(message: &str) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: message.to_string() }
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn validate_new_game_destination(save_path: &Path) -> Result<(), GameAppShellError> {
    validate_new_game_destination_inner(save_path, None)
}

#[cfg(feature = "gpu-runtime")]
fn validate_new_game_destination_for_asset_root(save_path: &Path, asset_root: &Path) -> Result<(), GameAppShellError> {
    validate_new_game_destination_inner(save_path, Some(asset_root))
}

#[cfg(feature = "gpu-runtime")]
fn validate_new_game_destination_inner(
    save_path: &Path,
    admitted_asset_root: Option<&Path>,
) -> Result<(), GameAppShellError> {
    if save_path.try_exists()? {
        return Err(invalid_launch("canonical New Game refuses to replace an existing save"));
    }
    if staging_save_path(save_path)?.try_exists()? || lineage_archive_root(save_path)?.try_exists()? {
        return Err(invalid_launch("canonical New Game staging or lineage target already exists"));
    }
    if let Ok(owned) = alife_runtime::owned_world_asset_root(save_path) {
        if admitted_asset_root
            .is_none_or(|active| !crate::production_voxel_frontend::same_path_identity(&owned, active))
            && owned.try_exists()?
        {
            return Err(invalid_launch("canonical New Game owned asset store already exists"));
        }
    }
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
fn staging_save_path(save_path: &Path) -> Result<PathBuf, GameAppShellError> {
    let name = save_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid_launch("canonical New Game save path requires a UTF-8 file name"))?;
    Ok(save_path.with_file_name(format!(".{name}.phase3-staging")))
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn lineage_archive_root(save_path: &Path) -> Result<PathBuf, GameAppShellError> {
    let parent = save_path.parent().ok_or_else(|| invalid_launch("canonical New Game save path requires a parent"))?;
    let stem = save_path
        .file_stem()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid_launch("canonical New Game save path requires a UTF-8 stem"))?;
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
    fn capture(asset_root: &Path) -> Result<Self, GameAppShellError> {
        let gpu_root = fs::canonicalize(asset_root)?.join("gpu-brain");
        let root_existed = gpu_root.exists();
        let existing_paths = collect_tree_paths(&gpu_root)?;
        Ok(Self { gpu_root, root_existed, existing_paths })
    }

    fn rollback(&self) -> Result<(), GameAppShellError> {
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
fn collect_tree_paths(root: &Path) -> Result<BTreeSet<PathBuf>, GameAppShellError> {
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
) -> Result<(), GameAppShellError> {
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
        Err(invalid_launch(&failures.join("; ")))
    }
}

#[cfg(feature = "gpu-runtime")]
fn remove_transaction_path(path: &Path, expect_dir: bool) -> Result<(), GameAppShellError> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => fs::remove_file(path)?,
        Ok(m) if expect_dir && m.is_dir() => fs::remove_dir_all(path)?,
        Ok(m) if !expect_dir && m.is_file() => fs::remove_file(path)?,
        Ok(_) => {
            return Err(invalid_launch(if expect_dir {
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
    use alife_core::Tick;
    #[test]
    #[ignore = "requires a production Vulkan GPU for a live and a staged population"]
    fn later_resident_corruption_rejects_staging_and_preserves_the_next_save() {
        use alife_runtime::{
            GpuAuthoritativeSession, GpuCheckpointAssetStore, GpuRuntimeError, GpuSessionConsumerKind,
        };
        use alife_world::persistence::PersistenceError;

        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let path = root.join("two-residents.json");
        let launch = create_canonical_new_game_runtime_with_founder(
            CanonicalNewGameLaunchRequest {
                world_seed: 21419,
                population: 2,
                disable_age_death: false,
                save_path: path.clone(),
                asset_root: root.to_owned(),
                config: gpu_new_game_config(21419),
                assets: AssetManifest::empty(),
            },
            NewGameFounderSelection::CertifiedStandard2048,
        )
        .unwrap();
        let mut live = launch.runtime;
        let (durable, before) = GpuDurableSaveManifest::open_loaded(&path, root).unwrap();
        assert_eq!(before.save.creatures.len(), 2);
        let first = before.save.creatures[0].gpu_brain.as_ref().unwrap();
        let second = before.save.creatures[1].gpu_brain.as_ref().unwrap();
        let asset = second.exact_cognitive_state.as_ref().unwrap();
        assert_ne!(asset, first.exact_cognitive_state.as_ref().unwrap());
        let entry = before.save.assets.entries.iter().find(|e| e.asset_id == asset.asset_id).unwrap();
        let file = root.join(&entry.relative_path);
        let original = fs::read(&file).unwrap();
        let mut corrupt = original.clone();
        corrupt[0] ^= 1;
        let store = GpuCheckpointAssetStore::new(root).unwrap();
        let restore = store.begin_restore(&before.save.assets).unwrap();
        let mut staging =
            GpuAuthoritativeSession::new(live.new_staging_like_live().unwrap(), GpuSessionConsumerKind::Gameplay);
        restore.restore_exact_brain(&mut staging, first).unwrap();
        // Replace a single file after inventory validation and a successful
        // resident restore, without changing its length or manifest entry.
        fs::write(&file, corrupt).unwrap();
        let rejected = restore.restore_exact_brain(&mut staging, second).expect_err("accepted corrupted state");
        assert!(
            matches!(
                rejected, GpuRuntimeError::Persistence(PersistenceError::DigestMismatch { ref asset_id, .. })
                if asset_id == &asset.asset_id
            ),
            "{rejected}"
        );
        drop(staging);
        let replacement = live.new_staging_like_live().unwrap();
        assert!(live.replace_from_durable_save(replacement, durable.clone()).is_err());
        fs::write(&file, original).unwrap();
        assert_eq!(durable.load().unwrap().digest, before.digest);
        assert_eq!(live.world_tick_for_test(), before.save.world.tick);
        assert_eq!(live.residency_summary().resident_count, 2);
        live.session_authority().ensure_neural_actions_available().unwrap();
        live.request_manual_checkpoint(path.clone()).unwrap();
        live.finish_checkpoint_publication(std::time::Duration::from_secs(90)).unwrap();
        assert_eq!(
            live.manual_checkpoint_status(),
            &crate::GpuManualCheckpointStatus::Complete { destination: path, checkpoint_tick: before.save.world.tick }
        );
        let after = durable.load().unwrap();
        assert!(after.save.world == before.save.world);
        assert!(after.save.creatures == before.save.creatures);
        let replacement = live.new_staging_like_live().unwrap();
        live.replace_from_durable_save(replacement, durable).unwrap();
        assert_eq!(live.residency_summary().resident_count, 2);
        live.session_authority().ensure_neural_actions_available().unwrap();
    }

    #[test]
    #[ignore = "requires a production Vulkan GPU and disk space for 50 exact resident brains"]
    fn certified_fifty_resident_creation_rollback_and_clean_retry() {
        const SEED: u64 = 21419;
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let request = CanonicalNewGameLaunchRequest {
            world_seed: SEED,
            population: 50,
            disable_age_death: false,
            save_path: root.join("new-game.json"),
            asset_root: root.to_owned(),
            config: gpu_new_game_config(SEED),
            assets: AssetManifest::empty(),
        };
        let gpu = root.join("gpu-brain");
        fs::create_dir(&gpu).unwrap();
        let sentinel = gpu.join("existing-asset.bin");
        fs::write(&sentinel, b"preserve").unwrap();
        // Use the same large-cohort path as the 1080p renderer. A failure
        // earlier in creation is not evidence that late rollback worked.
        let failure = create_canonical_new_game_runtime_inner(
            request.clone(),
            NewGameFounderSelection::CertifiedStandard2048,
            true,
            true,
        )
        .err()
        .expect("late failure was not triggered");
        assert!(failure.to_string().contains("test-forced late canonical New Game failure"), "{failure}");
        validate_new_game_destination(&request.save_path).unwrap();
        assert_eq!(collect_tree_paths(&gpu).unwrap(), BTreeSet::from([sentinel.clone()]));
        assert_eq!(fs::read(&sentinel).unwrap(), b"preserve");
        eprintln!("Rolled back a 50-resident certified launch after final publication on seed {SEED}");
        let launch =
            create_rendered_performance_cohort_runtime(request.clone(), NewGameFounderSelection::CertifiedStandard2048)
                .unwrap();
        assert_eq!(launch.runtime.residency_summary().resident_count, 50);
        assert_eq!(launch.runtime.world_tick_for_test(), Tick(0));
        assert_eq!(launch.exact_save.creatures.len(), 50);
        assert!(launch
            .exact_save
            .creatures
            .iter()
            .all(|c| c.brain_class == BrainScaleTier::Standard2048 && c.gpu_brain.is_some()));
        assert_eq!(fs::read(&sentinel).unwrap(), b"preserve");
        let reopened = PortableSaveFile::from_json_file(&request.save_path).unwrap();
        reopened.validate_with_asset_root(root).unwrap();
        assert!(reopened == launch.exact_save, "independent tick-zero read changed the saved cohort");
        eprintln!("Created and validated the exact 50 residents on a fresh retry, seed {SEED}");
    }

    fn staged_checkpoint_game(root: &Path) -> NewGameStage {
        stage_new_game(
            CanonicalNewGameLaunchRequest {
                world_seed: 21419,
                population: 4,
                disable_age_death: true,
                save_path: root.join("island.json"),
                asset_root: root.to_owned(),
                config: gpu_new_game_config(21419),
                assets: AssetManifest::empty(),
            },
            NewGameFounderSelection::CertifiedStandard2048,
            false,
        )
        .unwrap()
    }

    #[test]
    fn new_game_checkpoint_matches_repeated_live_projection_and_reopen() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let NewGameStage { mut game, sensor_profile, promotion } = staged_checkpoint_game(scratch.path());
        let mut expected = game.save.clone();
        // The staged world can be stale. Only the runtime owns the admitted world.
        game.save.world.disable_age_death = false;
        let launch = admit_staged_new_game(game, sensor_profile, promotion, false, || {
            GpuClosedLoopBackend::new_software_vulkan_runtime_test(GpuRuntimeProfile::production_v1())
        })
        .unwrap();
        let live = launch.runtime.world_snapshot();
        expected.replace_headless_world_snapshot(&live).unwrap();
        expected.validate_with_asset_root(scratch.path()).unwrap();
        let mut normalized = expected.clone();
        normalized.replace_headless_world_snapshot(&live).unwrap();
        assert_eq!(expected.world, normalized.world);
        expected.replace_headless_world_snapshot(&live).unwrap();
        assert!(expected.world.disable_age_death);
        assert_eq!(launch.exact_save.world, expected.world);
        assert!(serde_json::to_vec(&launch.exact_save.world).unwrap() == serde_json::to_vec(&expected.world).unwrap());
        assert_eq!(launch.exact_save.creatures.len(), 4);
        assert!(launch
            .exact_save
            .creatures
            .iter()
            .all(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some())));
        let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(&launch.save_path, scratch.path()).unwrap();
        assert_eq!(manifest.published_journal_len(&loaded).unwrap(), 0);
        assert_eq!(loaded.save, launch.exact_save);
        assert!(!staging_save_path(&launch.save_path).unwrap().exists());
    }

    #[test]
    fn new_game_checkpoint_rejects_invalid_staged_learning_before_publication() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let NewGameStage { mut game, sensor_profile, promotion } = staged_checkpoint_game(scratch.path());
        let path = game.save_path.clone();
        game.save.creatures.last_mut().unwrap().learning.lamarckian_mode_enabled = true;
        let error = admit_staged_new_game(game, sensor_profile, promotion, false, || {
            GpuClosedLoopBackend::new_software_vulkan_runtime_test(GpuRuntimeProfile::production_v1())
        })
        .err()
        .expect("invalid staged learning was accepted");
        assert!(
            matches!(
                &error,
                GameAppShellError::Persistence(alife_world::persistence::PersistenceError::InvalidConfig {
                    field: "learning.lamarckian_mode_enabled",
                    ..
                })
            ),
            "{error}"
        );
        assert!(!path.exists());
        assert!(!staging_save_path(&path).unwrap().exists());
        assert!(!lineage_archive_root(&path).unwrap().exists());
        assert!(!scratch.path().join("gpu-brain").exists());
    }

    #[test]
    fn anchored_v2_founder_runs_and_restores_on_offline_software_vulkan() {
        let seed = 246_810;
        let candidate = FoundationWeightAsset::decode_canonical(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/foundations/experimental-anchored-v2-research.alife-foundation"
        )))
        .unwrap();
        assert!(candidate.is_n2048_experimental_graph());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("alife-anchored-v2-software-{}-{nonce}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let candidate_path = root.join("candidate.alife-foundation");
        fs::write(&candidate_path, candidate.encode_canonical().unwrap()).unwrap();
        let mut config = RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512);
        config.features.gpu_backend_enabled = true;
        let launch = CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population: 1,
            disable_age_death: true,
            save_path: root.join("world.json"),
            asset_root: root.clone(),
            config,
            assets: AssetManifest::empty(),
        };
        let mut runtime = create_canonical_new_game_runtime_using_backend(
            launch,
            NewGameFounderSelection::N2048ExperimentalCandidate { asset_path: candidate_path },
            false,
            false,
            || {
                let backend =
                    GpuClosedLoopBackend::new_software_vulkan_runtime_test(GpuRuntimeProfile::production_v1())?;
                assert!(backend.is_software_runtime_test());
                assert_eq!(format!("{:?}", backend.software_runtime_test_adapter_info().unwrap().device_type), "Cpu");
                Ok(backend)
            },
        )
        .unwrap()
        .runtime;
        runtime.tick().unwrap();
        assert_eq!(runtime.world_tick_for_test(), Tick(1));
        crate::gpu_live_runtime::experimental_software_roundtrip_smoke(&mut runtime, &root, seed).unwrap();
        drop(runtime);
        std::fs::remove_dir_all(root).unwrap();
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

    #[test]
    fn fresh_builtin_island_founders_select_grounded_terrain_vision_and_compile_restorably() {
        // 1) BuiltinNano512 ordinary New Game (menu slot 0 / CLI default)
        let n512_stage = stage_new_game(
            request_for(240_901, 2, BrainScaleTier::Nano512),
            NewGameFounderSelection::BuiltinNano512,
            false,
        )
        .unwrap();
        assert_eq!(n512_stage.sensor_profile, SensorProfile::GroundedTerrainVisionV1);
        assert_eq!(n512_stage.game.save.config.brain_class, BrainScaleTier::Nano512);
        let n512_restored = PortableSaveFile::from_json_str(&serde_json::to_string(&n512_stage.game.save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
        let n512_foundation = FoundationWeightAsset::builtin_nano512_v1(n512_stage.sensor_profile).unwrap();
        for record in n512_restored.organism_registry().iter() {
            let proj = N512FounderFoundationProjection::compile(
                record.phenotype(),
                n512_stage.sensor_profile,
                &n512_foundation,
            )
            .unwrap();
            let inputs = proj.compiler_inputs().unwrap();
            let recompiled = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n512()).unwrap();
            assert_eq!(recompiled, *proj.compiled_phenotype());
            assert_eq!(recompiled.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
            assert!(recompiled
                .sensor_encoder()
                .assignments()
                .iter()
                .any(|a| a.source_group() == SensorEncoderSourceGroup::SensoryChannel && a.source_index() == 0));
        }

        // 2) BuiltinStandard2048 ordinary New Game (menu slot 1 / CLI --founder builtin-standard2048)
        let n2048_stage = stage_new_game(
            request_for(240_902, 2, BrainScaleTier::Standard2048),
            NewGameFounderSelection::BuiltinStandard2048,
            false,
        )
        .unwrap();
        assert_eq!(n2048_stage.sensor_profile, SensorProfile::GroundedTerrainVisionV1);
        assert_eq!(n2048_stage.game.save.config.brain_class, BrainScaleTier::Standard2048);
        let n2048_restored = PortableSaveFile::from_json_str(&serde_json::to_string(&n2048_stage.game.save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
        let n2048_foundation = FoundationWeightAsset::builtin_n2048_v1(n2048_stage.sensor_profile).unwrap();
        for record in n2048_restored.organism_registry().iter() {
            assert!(record.genome().n2048_foundation_candidate.is_none());
            let genome = record.phenotype().brain_genome.clone();
            let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
            let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
                &genome,
                &BrainCapacityClass::n2048(),
                &dev,
                n2048_stage.sensor_profile,
                &n2048_foundation,
            )
            .unwrap();
            let inputs = PhenotypeCompilerInputs::try_new_with_foundation_selection(
                genome,
                &BrainCapacityClass::n2048(),
                dev,
                n2048_stage.sensor_profile,
                phenotype.foundation_abi().clone(),
            )
            .unwrap();
            assert_eq!(PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap(), phenotype);
            assert_eq!(phenotype.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
            assert!(phenotype
                .sensor_encoder()
                .assignments()
                .iter()
                .any(|a| a.source_group() == SensorEncoderSourceGroup::HeardLanguage));
        }

        // 3) Rendered performance cohorts for built-ins also select GroundedTerrainVisionV1 without candidate blobs.
        let n2048_cohort = stage_new_game(
            request_for(240_903, 10, BrainScaleTier::Standard2048),
            NewGameFounderSelection::BuiltinStandard2048,
            true,
        )
        .unwrap();
        assert_eq!(n2048_cohort.sensor_profile, SensorProfile::GroundedTerrainVisionV1);
        assert!(n2048_cohort
            .game
            .world
            .organism_registry()
            .iter()
            .all(|r| r.genome().n2048_foundation_candidate.is_none()));
    }

    #[test]
    fn render_benchmark_scaled_choice_and_external_candidates_preserve_their_explicit_profiles() {
        let benchmark = stage_new_game(
            request_for(240_904, 50, BrainScaleTier::Nano512),
            NewGameFounderSelection::RenderBenchmarkNano512,
            false,
        )
        .unwrap();
        assert_eq!(benchmark.sensor_profile, SensorProfile::GroundedObjectSlotsV1);

        let scaled = stage_new_game(
            request_for(240_905, 1, BrainScaleTier::Nano512),
            NewGameFounderSelection::ScaledChoiceNociceptiveV1,
            false,
        )
        .unwrap();
        assert_eq!(scaled.sensor_profile, SensorProfile::GroundedObjectSlotsV1);

        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let tmp = std::env::temp_dir().join(format!("alife-candidate-profile-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let legacy_path = tmp.join("legacy-n2048.alife-foundation");
        let legacy_asset = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        fs::write(&legacy_path, legacy_asset.encode_canonical().unwrap()).unwrap();
        let legacy_stage = stage_new_game(
            request_for(240_906, 1, BrainScaleTier::Standard2048),
            NewGameFounderSelection::N2048Candidate { asset_path: legacy_path },
            false,
        )
        .unwrap();
        assert_eq!(legacy_stage.sensor_profile, SensorProfile::GroundedObjectSlotsV1);
        fs::remove_dir_all(&tmp).unwrap();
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
        let restored = PortableSaveFile::from_json_str(&serde_json::to_string(&stage.game.save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
        let mut records: Vec<_> = restored.organism_registry().iter().collect();
        records.sort_by_key(|r| r.organism_id().raw());
        assert_eq!(records.len(), 4);
        let weights = records[0].genome().n2048_foundation_candidate.as_ref().unwrap().weights();
        assert_eq!(weights.len(), 32_768);
        for rec in &records {
            assert_eq!(rec.genome().n2048_foundation_candidate.as_ref().unwrap().weights(), weights);
            assert_eq!(rec.genome().brain.construction.n2048_germline_branches, Some(512));
        }
        assert_eq!(
            records[0].phenotype().kin_scent,
            Some(alife_world::FoundingChemistryBreed::Hearthkin.kin_scent_signature())
        );
        assert_eq!(
            records[2].phenotype().kin_scent,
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
