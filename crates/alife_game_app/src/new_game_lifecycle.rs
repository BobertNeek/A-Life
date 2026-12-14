#[cfg(feature = "gpu-runtime")]
use std::{collections::BTreeSet, path::Path};
use std::{fs, path::PathBuf};

#[cfg(feature = "gpu-runtime")]
use alife_archive::LineageLibraryConfig;
#[cfg(feature = "gpu-runtime")]
use alife_core::ArchiveLearnedCapturePolicy;
#[cfg(any(test, feature = "gpu-runtime"))]
use alife_core::SensorProfile;
use alife_core::{BrainScaleTier, FoundationWeightAsset, PolicyBackend};
#[cfg(feature = "gpu-runtime")]
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{
    create_canonical_new_game, AssetManifest, CanonicalNewGameConfig, CanonicalNewGameReceipt,
    HeadlessWorld, PortableSaveFile, RuntimeConfig,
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

#[cfg(all(feature = "gpu-runtime", feature = "bevy-app"))]
pub(crate) fn gpu_new_game_config(seed: u64) -> RuntimeConfig {
    gpu_new_game_config_for_tier(seed, BrainScaleTier::Nano512)
}

#[cfg(all(feature = "gpu-runtime", feature = "bevy-app"))]
pub(crate) fn gpu_new_game_config_for_tier(seed: u64, tier: BrainScaleTier) -> RuntimeConfig {
    let mut config = RuntimeConfig::deterministic_default(seed, tier);
    config.features.gpu_backend_enabled = true;
    config
}

/// Explicit launch choice. Experimental candidates are never the default and
/// loaded individuals always use their saved genome, not this selection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum NewGameFounderSelection {
    #[default]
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
    pub fn parse(value: &str) -> Result<Self, GameAppShellError> {
        match value {
            "builtin-nano512" => Ok(Self::BuiltinNano512),
            "builtin-standard2048" | "builtin-n2048" => Ok(Self::BuiltinStandard2048),
            "render-benchmark-nano512" => Ok(Self::RenderBenchmarkNano512),
            "scaled-choice-nociceptive-v1" => Ok(Self::ScaledChoiceNociceptiveV1),
            _ if value.starts_with("n2048-experimental:")
                && value.len() > "n2048-experimental:".len() =>
            {
                Ok(Self::N2048ExperimentalCandidate {
                    asset_path: PathBuf::from(&value["n2048-experimental:".len()..]),
                })
            }
            _ if value.starts_with("n2048:") && value.len() > "n2048:".len() => {
                Ok(Self::N2048Candidate {
                    asset_path: PathBuf::from(&value["n2048:".len()..]),
                })
            }
            _ => Err(invalid_launch("unknown New Game founder selection")),
        }
    }
}

fn scaled_choice_candidate() -> Result<alife_core::Nano512ActionCreditCandidateV2, GameAppShellError>
{
    let asset = FoundationWeightAsset::decode_canonical(include_bytes!(
        "../../../assets/founders/scaled-choice-nociceptive-v1/candidate.alife-foundation"
    ))?;
    if asset.digest().bytes()
        != &[
            104, 116, 104, 6, 37, 197, 185, 216, 126, 151, 243, 186, 126, 206, 183, 220, 47, 7,
            179, 138, 47, 30, 187, 63, 130, 249, 2, 104, 54, 17, 237, 82,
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
    stage_new_game(request, founder, false)
}

fn stage_new_game(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
    rendered_cohort: bool,
) -> Result<StagedCanonicalNewGame, GameAppShellError> {
    let benchmark = founder == NewGameFounderSelection::RenderBenchmarkNano512;
    validate_stage_request(&request, rendered_cohort, benchmark)?;

    let mut config = if rendered_cohort {
        CanonicalNewGameConfig::rendered_performance(request.world_seed, request.population)?
    } else {
        CanonicalNewGameConfig::phase3(
            request.world_seed,
            if benchmark {
                alife_world::PHASE3_DEFAULT_POPULATION
            } else {
                request.population
            },
        )?
    };
    let nano512 = |profile| FoundationWeightAsset::builtin_nano512_v1(profile);
    #[cfg(feature = "gpu-runtime")]
    let promoted = match &founder {
        NewGameFounderSelection::DurableLearnedFounder { manifest_path } => {
            Some(crate::founder_promotion::read(manifest_path)?)
        }
        _ => None,
    };
    let mut game = match founder {
        NewGameFounderSelection::BuiltinNano512
        | NewGameFounderSelection::ScaledChoiceNociceptiveV1 => {
            let candidate = matches!(founder, NewGameFounderSelection::ScaledChoiceNociceptiveV1)
                .then(scaled_choice_candidate)
                .transpose()?;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(
                    &config,
                    &nano512(config.sensor_profile)?,
                    candidate.as_ref(),
                )?
            } else if let Some(candidate) = &candidate {
                alife_world::create_canonical_new_game_with_nociceptive_candidate(
                    &config, candidate,
                )?
            } else {
                create_canonical_new_game(&config, &nano512(config.sensor_profile)?)?
            }
        }
        NewGameFounderSelection::BuiltinStandard2048 => {
            config.brain_class = BrainScaleTier::Standard2048;
            let foundation = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
            if rendered_cohort {
                alife_world::create_canonical_rendered_performance_cohort(
                    &config,
                    &foundation,
                    None,
                )?
            } else {
                alife_world::create_canonical_new_game_builtin_n2048(&config, &foundation)?
            }
        }
        #[cfg(feature = "gpu-runtime")]
        NewGameFounderSelection::DurableLearnedFounder { .. } => {
            let tier = promoted
                .as_ref()
                .expect("durable founder breed loaded")
                .brain_scale_tier()?;
            config.brain_class = tier;
            match tier {
                BrainScaleTier::Nano512 => {
                    create_canonical_new_game(&config, &nano512(config.sensor_profile)?)?
                }
                BrainScaleTier::Standard2048 => {
                    let foundation =
                        FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
                    alife_world::create_canonical_new_game_builtin_n2048(&config, &foundation)?
                }
                _ => return Err(invalid_launch("unsupported durable founder brain class")),
            }
        }
        NewGameFounderSelection::RenderBenchmarkNano512 => {
            alife_world::create_canonical_render_benchmark(request.world_seed)?
        }
        NewGameFounderSelection::N2048Candidate { ref asset_path }
        | NewGameFounderSelection::N2048ExperimentalCandidate { ref asset_path } => {
            config.brain_class = BrainScaleTier::Standard2048;
            let asset = FoundationWeightAsset::decode_canonical(&fs::read(asset_path)?)?;
            config.sensor_profile = asset.manifest().sensor_profile();
            let experimental = matches!(
                founder,
                NewGameFounderSelection::N2048ExperimentalCandidate { .. }
            );
            if rendered_cohort {
                if experimental != asset.is_n2048_experimental_graph() {
                    return Err(alife_core::ScaffoldContractError::PhenotypeCompile.into());
                }
                alife_world::create_canonical_rendered_performance_cohort(&config, &asset, None)?
            } else if experimental {
                alife_world::create_canonical_new_game_with_n2048_experimental_candidate(
                    &config, &asset,
                )?
            } else {
                alife_world::create_canonical_new_game_with_n2048_candidate(&config, &asset)?
            }
        }
    };
    // Review captures can start at an actual saved world-clock phase. Normal
    // launches always use the standard world start, including release builds.
    #[cfg(debug_assertions)]
    let capture_clock = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR")
        .and_then(|_| std::env::var("ALIFE_GRAPHICS_CAPTURE_ISLAND_TICK").ok())
        .and_then(|value| value.parse::<u32>().ok());
    #[cfg(not(debug_assertions))]
    let capture_clock: Option<u32> = None;
    if let Some(offset) = capture_clock {
        game.world.enable_island_v2_at_for_new_game(offset)?;
    } else {
        game.world.enable_island_v2_for_new_game()?;
    }
    game.world
        .set_age_death_disabled_for_new_game(request.disable_age_death)?;
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some()
        && std::env::var("ALIFE_GRAPHICS_CAPTURE_FAMILY").as_deref() == Ok("generations")
    {
        game.prepare_island_generation_capture()?;
    } else {
        #[cfg(debug_assertions)]
        if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some()
            && std::env::var_os("ALIFE_GRAPHICS_CAPTURE_FAMILY").is_some()
        {
            game.world.prepare_island_family_capture()?;
            if matches!(
                std::env::var("ALIFE_GRAPHICS_CAPTURE_MENU").as_deref(),
                Ok("kinship" | "play")
            ) {
                stage_review_family(&mut game)?;
            }
        }
    }
    #[cfg(debug_assertions)]
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
        if let Ok(pose) = std::env::var("ALIFE_GRAPHICS_CAPTURE_HEARTHLING") {
            stage_review_portrait(&mut game.world, &pose)?;
        }
    }
    if game.world.organism_registry().len() != usize::from(request.population)
        || game.creatures.len() != usize::from(request.population)
        || game.receipt.founders.len() != usize::from(request.population)
    {
        return Err(invalid_launch(
            "canonical New Game population does not match the requested population",
        ));
    }

    // Keep founder summaries synchronized with Island placement and launch
    // staging adjustments before persisting the initial save.
    sync_founder_summaries(&mut game);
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
    if let Some(breed) = promoted {
        let mut staged = staged;
        crate::founder_promotion::stage(&mut staged, &breed)?;
        return Ok(staged);
    }
    Ok(staged)
}

fn sync_founder_summaries(game: &mut alife_world::CanonicalNewGame) {
    for creature in &mut game.creatures {
        if let Some(record) = game.world.organism_registry().get(creature.organism_id) {
            let body = record.biochemistry();
            creature.genome_id = record.genome().id;
            creature.development_tick = body.development.last_update_tick;
            creature.mind.tick = body.tick;
            creature.mind.homeostasis = body.homeostasis;
        }
    }
}

#[cfg(debug_assertions)]
fn stage_review_portrait(
    world: &mut alife_world::HeadlessWorld,
    pose: &str,
) -> Result<(), GameAppShellError> {
    let mut fields = pose.split(',');
    let [x, z, yaw] = [fields.next(), fields.next(), fields.next()].map(|field| {
        field
            .and_then(|field| field.parse::<f32>().ok())
            .filter(|value| value.is_finite())
    });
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

    let registry = game.world.organism_registry();
    let parent = |id| {
        registry
            .get(OrganismId(id))
            .ok_or_else(|| invalid_launch("review family is incomplete"))
    };
    let baby = parent(1)?;
    let child =
        CreatureGenome::reproduce(parent(2)?.genome(), parent(3)?.genome(), game.world.seed())?;
    let phenotype = child.express()?;
    let record = WorldOrganismRecord::newborn(
        baby.organism_id(),
        baby.world_entity_id(),
        child.clone(),
        phenotype,
        game.world.tick(),
    )
    .map_err(|error| invalid_launch(&error.to_string()))?;
    game.world.replace_organism_record_exact(record)?;
    let receipt = game
        .receipt
        .founders
        .iter_mut()
        .find(|founder| founder.organism_id == OrganismId(1))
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

#[cfg(all(feature = "gpu-runtime", feature = "bevy-app"))]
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
    create_canonical_new_game_runtime_inner(
        request,
        NewGameFounderSelection::default(),
        true,
        false,
    )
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
        // Keep the review cohort in one allocation while exercising the same
        // hardware kernels and the ordinary canonical tick path.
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

/// Explicit fixed-fixture seam. Absent from non-test app builds; normal New
/// Game keeps its required-hardware constructor and never falls back here.
#[cfg(all(test, feature = "gpu-tests"))]
pub(crate) fn create_canonical_new_game_software_runtime_test(
    request: CanonicalNewGameLaunchRequest,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    create_canonical_new_game_runtime_using_backend(
        request,
        NewGameFounderSelection::default(),
        false,
        false,
        || {
            GpuClosedLoopBackend::new_software_vulkan_runtime_test(
                GpuRuntimeProfile::production_v1(),
            )
        },
    )
}

#[cfg(feature = "gpu-runtime")]
fn create_canonical_new_game_runtime_using_backend(
    request: CanonicalNewGameLaunchRequest,
    founder: NewGameFounderSelection,
    force_late_failure_for_test: bool,
    rendered_cohort: bool,
    create_backend: impl FnOnce() -> Result<GpuClosedLoopBackend, alife_core::ScaffoldContractError>,
) -> Result<CanonicalNewGameLaunchResult, GameAppShellError> {
    let promotion = match &founder {
        NewGameFounderSelection::DurableLearnedFounder { manifest_path } => Some((
            manifest_path.clone(),
            crate::founder_promotion::read(manifest_path)?,
        )),
        _ => None,
    };
    let brain_class = match &founder {
        NewGameFounderSelection::BuiltinStandard2048
        | NewGameFounderSelection::N2048Candidate { .. }
        | NewGameFounderSelection::N2048ExperimentalCandidate { .. } => {
            BrainScaleTier::Standard2048
        }
        NewGameFounderSelection::DurableLearnedFounder { .. } => promotion
            .as_ref()
            .expect("durable founder breed loaded")
            .1
            .brain_scale_tier()?,
        _ => BrainScaleTier::Nano512,
    };
    let staged = stage_new_game(request, founder, rendered_cohort)?;
    let sensor_profile = staged
        .world
        .organism_registry()
        .iter()
        .next()
        .and_then(|record| record.genome().n2048_foundation_candidate.as_ref())
        .map_or(SensorProfile::GroundedObjectSlotsV1, |asset| {
            asset.manifest().sensor_profile()
        });
    let staging_path = staging_save_path(&staged.save_path)?;
    let archive_root = lineage_archive_root(&staged.save_path)?;
    if staging_path.exists() || archive_root.exists() {
        return Err(invalid_launch(
            "canonical New Game staging or lineage target already exists",
        ));
    }

    let population = usize::from(staged.receipt.requested_population);
    let final_save_path = staged.save_path.clone();
    let asset_root = staged.asset_root.clone();
    let gpu_assets_before = NewGameGpuAssetSnapshot::capture(&asset_root)?;
    let mut final_created = false;
    let result = (|| {
        let backend =
            create_backend().map_err(|error| GameAppShellError::NeuralBackendUnavailable {
                message: error.to_string(),
            })?;
        let promotion_backends = promotion
            .as_ref()
            .map(|_| {
                Ok::<_, GameAppShellError>((
                    backend.new_staging_like_live()?,
                    backend.new_staging_like_live()?,
                ))
            })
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
        let residency = runtime.residency_summary();
        if residency.handle_count != population
            || residency.resident_count != population
            || residency.memory_sidecar_count != population
            || residency.topology_sidecar_count != population
            || runtime.lineage_archive_manifest_count()? != Some(population as u64)
        {
            return Err(invalid_launch(
                "canonical New Game did not admit every founder to complete GPU residency",
            ));
        }

        let mut base_save = staged.save;
        base_save.replace_headless_world_snapshot(&runtime.world_snapshot())?;
        base_save.validate_with_asset_root(&asset_root)?;
        if let (Some((breed_path, breed)), Some((clone_backend, restore_backend))) =
            (promotion.as_ref(), promotion_backends)
        {
            let world = runtime.world_snapshot();
            runtime.attach_durable_checkpoint_boundary(
                &staging_path,
                &asset_root,
                base_save.clone(),
            )?;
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
        if exact_save.creatures.len() != population
            || exact_save
                .creatures
                .iter()
                .any(|creature| creature.gpu_brain.is_none())
        {
            return Err(invalid_launch(
                "canonical New Game exact checkpoint is missing a resident GPU brain",
            ));
        }
        exact_save.validate_with_asset_root(&asset_root)?;
        let staged_exact =
            GpuDurableSaveManifest::publish_snapshot(&staging_path, &asset_root, &exact_save)?;
        if staged_exact.save != exact_save {
            return Err(invalid_launch(
                "canonical New Game staging reload differs from the exact checkpoint",
            ));
        }

        std::fs::rename(&staging_path, &final_save_path)?;
        final_created = true;
        runtime.rebind_durable_checkpoint_boundary(&final_save_path, &asset_root, &exact_save)?;
        let (_, final_loaded) = GpuDurableSaveManifest::open_loaded(&final_save_path, &asset_root)?;
        if final_loaded.save != exact_save {
            return Err(invalid_launch(
                "canonical New Game final reload differs from the exact checkpoint",
            ));
        }
        if force_late_failure_for_test {
            return Err(invalid_launch(
                "test-forced late canonical New Game failure",
            ));
        }

        Ok(CanonicalNewGameLaunchResult {
            runtime,
            exact_save: final_loaded.save,
            save_path: final_save_path.clone(),
            asset_root: asset_root.clone(),
            receipt: staged.receipt,
        })
    })();

    match result {
        Ok(result) => Ok(result),
        Err(error) => {
            if let Err(rollback_error) = rollback_new_game_artifacts(
                &staging_path,
                final_created.then_some(final_save_path.as_path()),
                &archive_root,
                &gpu_assets_before,
            ) {
                return Err(invalid_launch(&format!(
                    "canonical New Game failed: {error}; rollback failed: {rollback_error}"
                )));
            }
            Err(error)
        }
    }
}

fn validate_stage_request(
    request: &CanonicalNewGameLaunchRequest,
    rendered_cohort: bool,
    benchmark: bool,
) -> Result<(), GameAppShellError> {
    let max_population = if rendered_cohort {
        alife_world::RENDERED_PERFORMANCE_MAX_POPULATION
    } else {
        alife_world::PHASE3_MAX_POPULATION
    };
    if benchmark && request.population != 50 {
        return Err(invalid_launch("renderer benchmark requires 50 creatures"));
    }
    if !benchmark
        && !(alife_world::PHASE3_MIN_POPULATION..=max_population).contains(&request.population)
    {
        return Err(invalid_launch(&format!(
            "New Game requires {} to {} creatures; requested {}",
            alife_world::PHASE3_MIN_POPULATION,
            max_population,
            request.population,
        )));
    }
    request.config.validate()?;
    if request.save_path.as_os_str().is_empty() || request.asset_root.as_os_str().is_empty() {
        return Err(invalid_launch("save path and asset root are required"));
    }
    if request.save_path.exists() {
        return Err(invalid_launch(
            "canonical New Game refuses to replace an existing save",
        ));
    }
    if request.config.deterministic_seed != request.world_seed
        || !matches!(
            request.config.brain_class,
            BrainScaleTier::Nano512 | BrainScaleTier::Standard2048
        )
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
    GameAppShellError::InvalidProductionFrontend {
        message: message.to_string(),
    }
}

#[cfg(feature = "gpu-runtime")]
fn staging_save_path(save_path: &std::path::Path) -> Result<PathBuf, GameAppShellError> {
    let file_name = save_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid_launch("canonical New Game save path requires a UTF-8 file name"))?;
    Ok(save_path.with_file_name(format!(".{file_name}.phase3-staging")))
}

#[cfg(feature = "gpu-runtime")]
fn lineage_archive_root(save_path: &std::path::Path) -> Result<PathBuf, GameAppShellError> {
    let parent = save_path
        .parent()
        .ok_or_else(|| invalid_launch("canonical New Game save path requires a parent"))?;
    let stem = save_path
        .file_stem()
        .and_then(|name| name.to_str())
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
        let asset_root = fs::canonicalize(asset_root)?;
        let gpu_root = asset_root.join("gpu-brain");
        let root_existed = gpu_root.exists();
        let existing_paths = collect_tree_paths(&gpu_root)?;
        Ok(Self {
            gpu_root,
            root_existed,
            existing_paths,
        })
    }

    fn rollback(&self) -> Result<(), GameAppShellError> {
        if !self.gpu_root.exists() {
            return Ok(());
        }
        if !self.root_existed {
            fs::remove_dir_all(&self.gpu_root)?;
            return Ok(());
        }
        let mut created = collect_tree_paths(&self.gpu_root)?
            .difference(&self.existing_paths)
            .cloned()
            .collect::<Vec<_>>();
        created.sort_by_key(|path| std::cmp::Reverse(path.components().count()));
        for path in created {
            let metadata = fs::symlink_metadata(&path)?;
            if metadata.is_dir() && !metadata.file_type().is_symlink() {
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
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            paths.insert(path.clone());
            if file_type.is_dir() && !file_type.is_symlink() {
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
        if let Err(error) = remove_transaction_file(path) {
            failures.push(error.to_string());
        }
    }
    if let Err(error) = remove_transaction_tree(archive_root) {
        failures.push(error.to_string());
    }
    if let Err(error) = gpu_assets.rollback() {
        failures.push(error.to_string());
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(invalid_launch(&failures.join("; ")))
    }
}

#[cfg(feature = "gpu-runtime")]
fn remove_transaction_file(path: &Path) -> Result<(), GameAppShellError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() || metadata.file_type().is_symlink() => {
            fs::remove_file(path)?;
        }
        Ok(_) => {
            return Err(invalid_launch(
                "New Game manifest rollback target is not a file",
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
fn remove_transaction_tree(path: &Path) -> Result<(), GameAppShellError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {
            fs::remove_dir_all(path)?;
        }
        Ok(metadata) if metadata.file_type().is_symlink() => fs::remove_file(path)?,
        Ok(_) => {
            return Err(invalid_launch(
                "New Game lineage rollback target is not a directory",
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{
        BrainCapacityClass, DevelopmentState, NormalizedScalar, OrganismId, PhenotypeCompiler,
        Tick, TrainingStageManifest,
    };

    #[test]
    fn n2048_new_game_save_reload_preserves_exact_candidate_and_class() {
        let seed = 240_826;
        let capacity = BrainCapacityClass::n2048();
        // Build the candidate on this founder's expressed graph, so reload
        // validates the same inherited coordinates and decoder ABI.
        let mut founder_config = CanonicalNewGameConfig::phase3(seed, 1).unwrap();
        founder_config.brain_class = BrainScaleTier::Standard2048;
        let initial_founder = alife_world::create_canonical_new_game_with_n2048_candidate(
            &founder_config,
            &FoundationWeightAsset::builtin_n2048_v1(founder_config.sensor_profile).unwrap(),
        )
        .unwrap();
        let genome = initial_founder
            .world
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .phenotype()
            .brain_genome
            .clone();
        let development =
            DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let native = PhenotypeCompiler::compile_testing_procedural_baseline(
            &genome,
            &capacity,
            &development,
            SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let source = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
        let (baseline, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(
            genome,
            development,
            source.clone(),
        )
        .unwrap();
        let mut weights = source.weights().to_vec();
        weights[0] = f32::from_bits(weights[0].to_bits() ^ 1);
        let candidate = FoundationWeightAsset::from_trained_weights(
            &baseline,
            weights,
            TrainingStageManifest::bootstrap(),
        )
        .unwrap();
        assert_ne!(candidate.digest(), source.digest());
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "alife-n2048-new-game-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        let candidate_path = root.join("candidate.alife-foundation");
        fs::write(&candidate_path, candidate.encode_canonical().unwrap()).unwrap();
        let mut config = RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512);
        config.features.gpu_backend_enabled = true;
        let staged = stage_phase3_new_game_with_founder(
            CanonicalNewGameLaunchRequest {
                world_seed: seed,
                population: 1,
                disable_age_death: true,
                save_path: root.join("world.json"),
                asset_root: root.clone(),
                config,
                assets: AssetManifest::empty(),
            },
            NewGameFounderSelection::parse(&format!("n2048:{}", candidate_path.display())).unwrap(),
        )
        .unwrap();
        assert_eq!(staged.save.config.brain_class, BrainScaleTier::Standard2048);
        assert_eq!(
            staged.save.creatures[0].brain_class,
            BrainScaleTier::Standard2048
        );
        staged.save.to_json_file(&staged.save_path).unwrap();
        // Loading must depend on the saved genome, not the original CLI asset path.
        fs::remove_file(&candidate_path).unwrap();
        let loaded = PortableSaveFile::from_json_file(&staged.save_path).unwrap();
        loaded.validate_with_asset_root(&root).unwrap();
        assert_eq!(loaded.config.brain_class, BrainScaleTier::Standard2048);
        let world = loaded.restore_headless_world().unwrap();
        assert!(world.age_death_disabled());
        assert_eq!(
            world.canonical_signature_digest().unwrap(),
            staged.world.canonical_signature_digest().unwrap()
        );
        let admission = world
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .authoritative_admission_at(world.tick())
            .unwrap();
        let restored_asset = admission.genome.n2048_foundation_candidate.unwrap();
        assert_eq!(
            restored_asset.encode_canonical().unwrap(),
            candidate.encode_canonical().unwrap()
        );
        let brain_genome = admission.phenotype.brain_genome;
        let development = DevelopmentState::new(
            brain_genome.id,
            Tick::ZERO,
            NormalizedScalar::new(1.0).unwrap(),
        );
        let (compiled, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(
            brain_genome,
            development,
            restored_asset,
        )
        .unwrap();
        assert_eq!(compiled.brain_class_id(), BrainCapacityClass::N2048_ID);
        assert_eq!(
            compiled
                .synapses()
                .iter()
                .map(|synapse| synapse.genetic_weight().to_bits())
                .collect::<Vec<_>>(),
            candidate
                .weights()
                .iter()
                .map(|weight| weight.to_bits())
                .collect::<Vec<_>>()
        );
        fs::remove_file(&staged.save_path).unwrap();
        fs::remove_dir(&root).unwrap();
    }

    #[test]
    fn builtin_standard2048_new_game_stages_saves_and_reloads_cleanly() {
        assert_eq!(
            NewGameFounderSelection::parse("builtin-standard2048").unwrap(),
            NewGameFounderSelection::BuiltinStandard2048
        );
        assert_eq!(
            NewGameFounderSelection::parse("builtin-n2048").unwrap(),
            NewGameFounderSelection::BuiltinStandard2048
        );
        let seed = 240_926;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "alife-builtin-n2048-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        let mut config = RuntimeConfig::deterministic_default(seed, BrainScaleTier::Standard2048);
        config.features.gpu_backend_enabled = true;
        let staged = stage_phase3_new_game_with_founder(
            CanonicalNewGameLaunchRequest {
                world_seed: seed,
                population: 2,
                disable_age_death: false,
                save_path: root.join("world.json"),
                asset_root: root.clone(),
                config,
                assets: AssetManifest::empty(),
            },
            NewGameFounderSelection::BuiltinStandard2048,
        )
        .unwrap();
        assert_eq!(staged.save.config.brain_class, BrainScaleTier::Standard2048);
        assert_eq!(staged.save.creatures.len(), 2);
        assert!(staged
            .save
            .creatures
            .iter()
            .all(|creature| creature.brain_class == BrainScaleTier::Standard2048));
        staged.save.to_json_file(&staged.save_path).unwrap();
        let loaded = PortableSaveFile::from_json_file(&staged.save_path).unwrap();
        loaded.validate_with_asset_root(&root).unwrap();
        assert_eq!(loaded.config.brain_class, BrainScaleTier::Standard2048);
        let world = loaded.restore_headless_world().unwrap();
        for record in world.organism_registry().iter() {
            assert_eq!(
                record.genome().foundation.brain_class_id,
                BrainCapacityClass::N2048_ID
            );
            assert!(record.genome().n2048_foundation_candidate.is_none());
        }
        fs::remove_file(&staged.save_path).unwrap();
        fs::remove_dir(&root).unwrap();
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn anchored_v2_founder_runs_and_restores_on_offline_software_vulkan() {
        let seed = 246_810;
        let candidate = FoundationWeightAsset::decode_canonical(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/foundations/experimental-anchored-v2-research.alife-foundation"
        )))
        .unwrap();
        assert!(candidate.is_n2048_experimental_graph());
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "alife-anchored-v2-software-{}-{nonce}",
            std::process::id()
        ));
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
            NewGameFounderSelection::N2048ExperimentalCandidate {
                asset_path: candidate_path,
            },
            false,
            false,
            || {
                let backend = GpuClosedLoopBackend::new_software_vulkan_runtime_test(
                    GpuRuntimeProfile::production_v1(),
                )?;
                assert!(backend.is_software_runtime_test());
                assert_eq!(
                    format!(
                        "{:?}",
                        backend
                            .software_runtime_test_adapter_info()
                            .unwrap()
                            .device_type
                    ),
                    "Cpu"
                );
                Ok(backend)
            },
        )
        .unwrap()
        .runtime;
        runtime.tick().unwrap();
        assert_eq!(runtime.world_tick_for_test(), Tick(1));
        crate::gpu_live_runtime::experimental_software_roundtrip_smoke(&mut runtime, &root, seed)
            .unwrap();
        drop(runtime);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    #[ignore = "manual 50-resident live tick performance benchmark"]
    fn benchmark_fifty_resident_live_ticks() {
        fn run_cohort(
            label: &str,
            founder: NewGameFounderSelection,
            rendered_cohort: bool,
            warmup_ticks: usize,
            measured_ticks: usize,
        ) {
            let seed = 240_824_u64;
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "alife-bench-50-{label}-{}-{nonce}",
                std::process::id()
            ));
            let asset_root = root.join("assets");
            fs::create_dir_all(&asset_root).unwrap();
            let mut config = RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512);
            config.features.gpu_backend_enabled = true;
            let request = CanonicalNewGameLaunchRequest {
                world_seed: seed,
                population: 50,
                disable_age_death: true,
                save_path: root.join("world.json"),
                asset_root,
                config,
                assets: AssetManifest::empty(),
            };
            let profile = GpuRuntimeProfile::production_v1();
            eprintln!(
                "=== STARTING BENCH {label} (growth_chunk_slots={}) ===",
                profile.growth_chunk_slots
            );
            let mut runtime = create_canonical_new_game_runtime_using_backend(
                request,
                founder,
                false,
                rendered_cohort,
                || GpuClosedLoopBackend::new_required(profile),
            )
            .unwrap()
            .runtime;
            runtime.set_performance_measurement_enabled(true);

            let mut warmed = 0usize;
            while warmed < warmup_ticks {
                match runtime.tick_outcome().unwrap() {
                    crate::GpuLiveTickOutcome::Progressed(_) => warmed += 1,
                    crate::GpuLiveTickOutcome::NoProgress(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
                let _ = runtime.take_completed_neural_timing_sample();
            }

            let before = runtime.performance_metrics();
            let started = std::time::Instant::now();
            let mut progressed = 0usize;
            let mut gpu_inf_ns = 0_u64;
            let mut gpu_plas_ns = 0_u64;
            let mut gpu_samples = 0_u64;
            while progressed < measured_ticks {
                match runtime.tick_outcome().unwrap() {
                    crate::GpuLiveTickOutcome::Progressed(_) => {
                        progressed += 1;
                        if let Some(sample) = runtime.take_completed_neural_timing_sample() {
                            let inf_ns = ((u128::from(sample.inference_timestamp_ticks)
                                * u128::from(sample.timestamp_period_ns_q24))
                                >> 24) as u64;
                            let plas_ns = ((u128::from(sample.plasticity_timestamp_ticks)
                                * u128::from(sample.timestamp_period_ns_q24))
                                >> 24) as u64;
                            gpu_inf_ns = gpu_inf_ns.saturating_add(inf_ns);
                            gpu_plas_ns = gpu_plas_ns.saturating_add(plas_ns);
                            gpu_samples += 1;
                        }
                    }
                    crate::GpuLiveTickOutcome::NoProgress(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            }
            let elapsed = started.elapsed();
            let after = runtime.performance_metrics();
            let d = after.delta_from(before);
            let n = progressed as f64;
            let ms = |ns: u64| ns as f64 / 1_000_000.0 / n;
            let tick_ms = ms(d.tick_wall_ns);
            let tps = n / elapsed.as_secs_f64();
            let commit_sub = d.learning_transaction_wall_ns
                + d.sidecar_memory_wall_ns
                + d.sidecar_topology_wall_ns
                + d.cognitive_authority_seal_wall_ns;
            let commit_unattrib = d.sealed_commit_total_wall_ns.saturating_sub(commit_sub);
            let top_measured = d.rollback_world_clone_wall_ns
                + d.rollback_residents_clone_wall_ns
                + d.tick_preamble_wall_ns
                + d.perception_sleep_preparation_wall_ns
                + d.sleep_promotion_wall_ns
                + d.neural_input_rows_wall_ns
                + d.neural_input_batch_validation_wall_ns
                + d.inference_transaction_wall_ns
                + d.selection_prepare_wall_ns
                + d.seal_world_body_biochemistry_wall_ns
                + d.sealed_commit_total_wall_ns
                + d.world_authority_advance_wall_ns
                + d.world_ecology_wall_ns
                + d.resident_synchronize_wall_ns
                + d.passive_observation_wall_ns
                + d.population_reconcile_wall_ns
                + d.sleep_persistence_wall_ns;
            let top_unattrib = d.tick_wall_ns.saturating_sub(top_measured);
            println!("=== BENCH {label} (pop=50, warmup={warmup_ticks}, measured={progressed}, adapter={}) ===", runtime.authority_telemetry().adapter);
            println!(
                "wall_elapsed={:.3}s  tps={:.2}  tick_wall={:.2} ms/tick",
                elapsed.as_secs_f64(),
                tps,
                tick_ms
            );
            if gpu_samples > 0 {
                println!(
                    "gpu_timestamps (n={gpu_samples}): inference={:.3} ms  plasticity={:.3} ms",
                    gpu_inf_ns as f64 / 1_000_000.0 / gpu_samples as f64,
                    gpu_plas_ns as f64 / 1_000_000.0 / gpu_samples as f64,
                );
            }
            println!(
                "  rollback_world_clone       : {:6.2} ms",
                ms(d.rollback_world_clone_wall_ns)
            );
            println!(
                "  rollback_residents_clone   : {:6.2} ms",
                ms(d.rollback_residents_clone_wall_ns)
            );
            println!(
                "  tick_preamble              : {:6.2} ms (index={:.2})",
                ms(d.tick_preamble_wall_ns),
                ms(d.perception_index_wall_ns)
            );
            println!("  perception_sleep_prep      : {:6.2} ms (sleep={:.2}, grounded={:.2}, vis={:.2}, cand={:.2}, terr={:.2}, attn={:.2}, rec={:.2}, proj={:.2}, fin={:.2}, up={:.2})",
                ms(d.perception_sleep_preparation_wall_ns),
                ms(d.preparation_sleep_eligibility_replay_wall_ns),
                ms(d.preparation_grounded_perception_wall_ns),
                ms(d.perception_visibility_wall_ns),
                ms(d.candidate_enumeration_wall_ns),
                ms(d.perception_terrain_vision_wall_ns),
                ms(d.preparation_attention_context_wall_ns),
                ms(d.preparation_routed_recall_wall_ns),
                ms(d.preparation_cognitive_projection_wall_ns),
                ms(d.preparation_routed_finalize_wall_ns),
                ms(d.preparation_gpu_upload_wall_ns),
            );
            println!(
                "  neural_input_rows          : {:6.2} ms (batch_val={:.2})",
                ms(d.neural_input_rows_wall_ns),
                ms(d.neural_input_batch_validation_wall_ns)
            );
            println!(
                "  inference_transaction      : {:6.2} ms",
                ms(d.inference_transaction_wall_ns)
            );
            println!(
                "  selection_prepare          : {:6.2} ms",
                ms(d.selection_prepare_wall_ns)
            );
            println!(
                "  seal_world_body_biochem    : {:6.2} ms",
                ms(d.seal_world_body_biochemistry_wall_ns)
            );
            println!(
                "  sealed_commit_total        : {:6.2} ms",
                ms(d.sealed_commit_total_wall_ns)
            );
            println!(
                "    learning_transaction     : {:6.2} ms",
                ms(d.learning_transaction_wall_ns)
            );
            println!(
                "    sidecar_memory           : {:6.2} ms",
                ms(d.sidecar_memory_wall_ns)
            );
            println!(
                "    sidecar_topology         : {:6.2} ms (obs={:.2}, life={:.2})",
                ms(d.sidecar_topology_wall_ns),
                ms(d.sidecar_topology_observe_wall_ns),
                ms(d.sidecar_topology_lifecycle_wall_ns),
            );
            println!(
                "    cognitive_authority_seal : {:6.2} ms (state_hash={:.2})",
                ms(d.cognitive_authority_seal_wall_ns),
                ms(d.state_reference_hash_wall_ns),
            );
            println!(
                "    commit_unattributed      : {:6.2} ms",
                ms(commit_unattrib)
            );
            println!(
                "  world_authority_advance    : {:6.2} ms",
                ms(d.world_authority_advance_wall_ns)
            );
            println!(
                "  world_ecology              : {:6.2} ms",
                ms(d.world_ecology_wall_ns)
            );
            println!(
                "  resident_synchronize       : {:6.2} ms",
                ms(d.resident_synchronize_wall_ns)
            );
            println!(
                "  passive_observation        : {:6.2} ms",
                ms(d.passive_observation_wall_ns)
            );
            println!(
                "  population_reconcile       : {:6.2} ms",
                ms(d.population_reconcile_wall_ns)
            );
            println!(
                "  sleep_persistence          : {:6.2} ms",
                ms(d.sleep_persistence_wall_ns)
            );
            println!("  top_level_unattributed     : {:6.2} ms", ms(top_unattrib));
            drop(runtime);
            let _ = fs::remove_dir_all(root);
        }

        run_cohort(
            "Nano512",
            NewGameFounderSelection::BuiltinNano512,
            true,
            80,
            100,
        );

        // Matched 50-resident Standard2048 cohort on the same island layout
        // using the built-in N2048 v1 foundation asset.
        {
            let label = "Standard2048";
            let warmup_ticks = 40usize;
            let measured_ticks = 60usize;
            let seed = 240_824_u64;
            let mut config =
                alife_world::CanonicalNewGameConfig::rendered_performance(seed, 50).unwrap();
            let nano_foundation =
                alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)
                    .unwrap();
            let mut staged = alife_world::create_canonical_rendered_performance_cohort(
                &config,
                &nano_foundation,
                None,
            )
            .unwrap();
            let n2048_foundation =
                alife_core::FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile).unwrap();
            let manifest = n2048_foundation.manifest();
            let n2048_identity = alife_core::FoundationGeneticIdentity::new(
                manifest.foundation_id().raw(),
                manifest.foundation_version().raw() as u16,
                manifest.compatibility_family_id().raw(),
                alife_core::BrainCapacityClass::N2048_ID,
            )
            .unwrap();
            let records: Vec<_> = staged.world.organism_registry().iter().cloned().collect();
            for (slot, old_record) in records.into_iter().enumerate() {
                let founder_seed = config
                    .founder_seed_base
                    .wrapping_add((slot as u64).wrapping_mul(1_009));
                let mut genome =
                    alife_core::CreatureGenome::early_mammal_founder(founder_seed, n2048_identity)
                        .unwrap();
                genome.body.metabolic_turnover_log2 =
                    old_record.genome().body.metabolic_turnover_log2;
                let phenotype = genome.express().unwrap();
                let replacement = alife_world::WorldOrganismRecord::newborn(
                    old_record.organism_id(),
                    old_record.world_entity_id(),
                    genome,
                    phenotype,
                    alife_core::Tick::ZERO,
                )
                .unwrap();
                staged
                    .world
                    .replace_organism_record_exact(replacement)
                    .unwrap();
            }
            staged.world.enable_island_v2_for_new_game().unwrap();
            staged
                .world
                .set_age_death_disabled_for_new_game(true)
                .unwrap();
            let _ = &mut config;
            let profile = GpuRuntimeProfile::production_v1();
            eprintln!(
                "=== STARTING BENCH {label} (growth_chunk_slots={}) ===",
                profile.growth_chunk_slots
            );
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "alife-bench-50-{label}-{}-{nonce}",
                std::process::id()
            ));
            let archive_root = root.join("lineage");
            fs::create_dir_all(&archive_root).unwrap();
            let backend = GpuClosedLoopBackend::new_required(profile).unwrap();
            let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
                backend,
                staged.world,
                seed,
                BrainScaleTier::Standard2048,
                alife_core::SensorProfile::GroundedObjectSlotsV1,
                LineageLibraryConfig::profile_default(&archive_root),
                format!("bench-n2048-{seed}"),
                ArchiveLearnedCapturePolicy::GeneticOnly,
            )
            .unwrap();
            runtime.set_performance_measurement_enabled(true);

            let mut warmed = 0usize;
            while warmed < warmup_ticks {
                match runtime.tick_outcome().unwrap() {
                    crate::GpuLiveTickOutcome::Progressed(_) => warmed += 1,
                    crate::GpuLiveTickOutcome::NoProgress(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
                let _ = runtime.take_completed_neural_timing_sample();
            }

            let before = runtime.performance_metrics();
            let started = std::time::Instant::now();
            let mut progressed = 0usize;
            let mut gpu_inf_ns = 0_u64;
            let mut gpu_plas_ns = 0_u64;
            let mut gpu_samples = 0_u64;
            while progressed < measured_ticks {
                match runtime.tick_outcome().unwrap() {
                    crate::GpuLiveTickOutcome::Progressed(_) => {
                        progressed += 1;
                        if let Some(sample) = runtime.take_completed_neural_timing_sample() {
                            let inf_ns = ((u128::from(sample.inference_timestamp_ticks)
                                * u128::from(sample.timestamp_period_ns_q24))
                                >> 24) as u64;
                            let plas_ns = ((u128::from(sample.plasticity_timestamp_ticks)
                                * u128::from(sample.timestamp_period_ns_q24))
                                >> 24) as u64;
                            gpu_inf_ns = gpu_inf_ns.saturating_add(inf_ns);
                            gpu_plas_ns = gpu_plas_ns.saturating_add(plas_ns);
                            gpu_samples += 1;
                        }
                    }
                    crate::GpuLiveTickOutcome::NoProgress(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            }
            let elapsed = started.elapsed();
            let after = runtime.performance_metrics();
            let d = after.delta_from(before);
            let n = progressed as f64;
            let ms = |ns: u64| ns as f64 / 1_000_000.0 / n;
            let tick_ms = ms(d.tick_wall_ns);
            let tps = n / elapsed.as_secs_f64();
            let commit_sub = d.learning_transaction_wall_ns
                + d.sidecar_memory_wall_ns
                + d.sidecar_topology_wall_ns
                + d.cognitive_authority_seal_wall_ns;
            let commit_unattrib = d.sealed_commit_total_wall_ns.saturating_sub(commit_sub);
            println!("=== BENCH {label} (pop=50, warmup={warmup_ticks}, measured={progressed}, adapter={}) ===", runtime.authority_telemetry().adapter);
            println!(
                "wall_elapsed={:.3}s  tps={:.2}  tick_wall={:.2} ms/tick",
                elapsed.as_secs_f64(),
                tps,
                tick_ms
            );
            if gpu_samples > 0 {
                println!(
                    "gpu_timestamps (n={gpu_samples}): inference={:.3} ms  plasticity={:.3} ms",
                    gpu_inf_ns as f64 / 1_000_000.0 / gpu_samples as f64,
                    gpu_plas_ns as f64 / 1_000_000.0 / gpu_samples as f64,
                );
            }
            println!(
                "  rollback_world_clone       : {:6.2} ms",
                ms(d.rollback_world_clone_wall_ns)
            );
            println!(
                "  rollback_residents_clone   : {:6.2} ms",
                ms(d.rollback_residents_clone_wall_ns)
            );
            println!(
                "  tick_preamble              : {:6.2} ms (index={:.2})",
                ms(d.tick_preamble_wall_ns),
                ms(d.perception_index_wall_ns)
            );
            println!(
                "  perception_sleep_prep      : {:6.2} ms",
                ms(d.perception_sleep_preparation_wall_ns)
            );
            println!(
                "  inference_transaction      : {:6.2} ms",
                ms(d.inference_transaction_wall_ns)
            );
            println!(
                "  selection_prepare          : {:6.2} ms",
                ms(d.selection_prepare_wall_ns)
            );
            println!(
                "  seal_world_body_biochem    : {:6.2} ms",
                ms(d.seal_world_body_biochemistry_wall_ns)
            );
            println!("  sealed_commit_total        : {:6.2} ms (learn={:.2}, mem={:.2}, topo={:.2}, seal={:.2}, unattrib={:.2})",
                ms(d.sealed_commit_total_wall_ns),
                ms(d.learning_transaction_wall_ns),
                ms(d.sidecar_memory_wall_ns),
                ms(d.sidecar_topology_wall_ns),
                ms(d.cognitive_authority_seal_wall_ns),
                ms(commit_unattrib),
            );
            drop(runtime);
            let _ = fs::remove_dir_all(root);
        }
    }
}
