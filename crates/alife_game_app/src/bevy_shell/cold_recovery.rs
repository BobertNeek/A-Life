//! The package's Play shortcut owns a console. A failed launcher Island has no
//! running world and must never acquire a substitute until the player chooses one.
use super::{prepare_production_runtime, restore_production_runtime, run_prepared_window};
use crate::production_voxel_frontend::{preflight_confirmed_world, validate_production_population_budget};
use crate::production_voxel_renderer::{menu, renderer_benchmark};
use crate::{
    GameAppShellError, GpuDurableSaveManifest, GpuLiveBrainRuntime, GpuLoadedSaveManifest, GpuSaveManifestDigest,
    ProductionRunMode, ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, ProductionWorldSource,
};
use std::{
    fs,
    io::{self, BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
};

fn unavailable(message: &str) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: message.into() }
}

fn interactive(launch: &ProductionVoxelLaunchConfig) -> bool {
    !launch.dry_run
        && !launch.record_performance
        && launch.smoke_seconds.is_none()
        && launch.run_mode != Some(ProductionRunMode::HeadlessMaxSpeed)
        && !renderer_benchmark::enabled()
        && std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_none()
        && std::env::var("ALIFE_BACKGROUND_RENDER").as_deref() != Ok("1")
}

// Match preflight precedence. A persisted headless mode can drive startup
// when neither an explicit speed nor a player-settings file supersedes it.
fn saved_headless(launch: &ProductionVoxelLaunchConfig) -> bool {
    launch.run_mode.is_none()
        && !crate::default_player_settings_path_for_launch(launch).exists()
        && crate::Fvr05ProductionUxSettings::from_json_file(launch.interface_settings_path())
            .is_ok_and(|settings| settings.playback_mode() == ProductionRunMode::HeadlessMaxSpeed)
}

// Read the authority and its referenced assets and journal without opening a
// lineage library, constructing a GPU runtime, migrating or publishing anything.
fn inspect(launch: &ProductionVoxelLaunchConfig, path: &Path) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
    let metadata = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return Err(unavailable("World pointer is a reparse point"));
        }
    }
    if !metadata.is_file() {
        return Err(unavailable("World pointer is not a regular file"));
    }
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(path, &launch.app_launch.asset_root)?;
    manifest.published_journal_len(&loaded)?;
    let save = &loaded.save;
    if save.config.brain_policy.policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
        || save.world.organism_records.is_none()
    {
        return Err(unavailable("World lacks a production GPU policy or organism records"));
    }
    let population = u16::try_from(save.creatures.len()).map_err(|_| unavailable("Unsupported saved population"))?;
    validate_production_population_budget(launch.profile_id, population)?;
    Ok(loaded)
}

fn launcher_save_failed(launch: &ProductionVoxelLaunchConfig, error: &GameAppShellError) -> bool {
    // A device, installation or publication failure is not permission to
    // change worlds. Require independent evidence of a failed save read.
    match error {
        GameAppShellError::NeuralBackendUnavailable { .. }
        | GameAppShellError::GpuCheckpointManifestConflict { .. }
        | GameAppShellError::GpuRuntime(
            crate::GpuRuntimeError::GpuCheckpointManifestConflict { .. }
            | crate::GpuRuntimeError::GpuCheckpointAuthorityPostCommitValidation { .. },
        ) => {
            return false;
        }
        GameAppShellError::Archive(_) => return true,
        _ => {}
    }
    let path = &launch.app_launch.save_path;
    let Ok(save) = alife_world::PortableSaveFile::from_json_file(path) else { return true };
    if launch.validate_resume(path, &save).is_err()
        || save.validate_with_asset_root(&launch.app_launch.asset_root).is_err()
    {
        return true;
    }
    drop(save);
    inspect(launch, path).and_then(|loaded| launch.validate_resume(path, &loaded.save)).is_err()
}

struct Choice {
    number: usize,
    path: PathBuf,
    seed: u64,
    tick: u64,
    digest: GpuSaveManifestDigest,
}

fn choose(
    launch: &ProductionVoxelLaunchConfig,
    failure: GameAppShellError,
    mut input: impl BufRead,
    mut output: impl Write,
) -> Result<Option<Choice>, GameAppShellError> {
    writeln!(output, "Could not open the launcher Island. {failure}")?;
    let root = launch.world_data_directory().join("world-slots");
    let mut choices = Vec::new();
    for (number, path) in menu::recovery_world_paths(&root) {
        match inspect(launch, &path) {
            Ok(loaded) => {
                let seed = loaded.save.deterministic_seed;
                let tick = loaded.save.world.tick.raw();
                writeln!(output, "  World {number}    Seed {seed}    Tick {tick}")?;
                choices.push(Choice { number, path, seed, tick, digest: loaded.digest });
            }
            Err(GameAppShellError::Io(e)) if e.kind() == io::ErrorKind::NotFound => {}
            Err(error) => writeln!(output, "  World {number} unavailable. {error}")?,
        }
    }
    if choices.is_empty() {
        return Err(failure);
    }
    loop {
        write!(output, "Choose a World number or press Enter to quit: ")?;
        output.flush()?;
        let mut line = String::new();
        input.read_line(&mut line)?;
        if line.trim().is_empty() {
            return Ok(None);
        }
        let number = line.trim().parse::<usize>().ok();
        let Some(index) = choices.iter().position(|choice| Some(choice.number) == number) else {
            writeln!(output, "Choose one of the listed Worlds.")?;
            continue;
        };
        let choice = &choices[index];
        write!(
            output,
            "Load World {} at seed {}, tick {}? Type YES to load or press Enter to quit: ",
            choice.number, choice.seed, choice.tick
        )?;
        output.flush()?;
        line.clear();
        input.read_line(&mut line)?;
        if line.trim().eq_ignore_ascii_case("yes") {
            return Ok(Some(choices.swap_remove(index)));
        }
        if line.trim().is_empty() {
            return Ok(None);
        }
    }
}

fn confirm_destination(
    launch: &mut ProductionVoxelLaunchConfig,
    choice: &Choice,
) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
    let root = launch.world_data_directory().join("world-slots");
    if !menu::recovery_world_paths(&root).iter().any(|(n, path)| *n == choice.number && path == &choice.path) {
        return Err(unavailable("The selected World moved. Select it again."));
    }
    let loaded = inspect(launch, &choice.path)?;
    GpuLiveBrainRuntime::verify_load_generation(&loaded, Some(&choice.digest))?;
    launch.world_source = ProductionWorldSource::LoadExisting;
    launch.app_launch.save_path.clone_from(&choice.path);
    Ok(loaded)
}

/// Only the package's automatic Play selection may offer another World. A
/// missing launcher Island (LoadExisting) here must never fall through to the demo.
/// Cancellation exits without a fabricated launch summary or a quit checkpoint.
pub fn run_production_voxel_player_window(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<Option<ProductionVoxelLaunchSummary>, GameAppShellError> {
    if launch.population.is_some() || !interactive(launch) {
        return Err(unavailable("Interactive Play requires a graphical player session"));
    }
    let mut launch = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    let failure = match launch.world_source {
        ProductionWorldSource::Resume { .. } => match prepare_production_runtime(&launch) {
            Ok((admitted, summary, runtime)) => {
                return run_prepared_window(&admitted, summary, runtime, None).map(Some)
            }
            Err(error) if launcher_save_failed(&launch, &error) => error,
            Err(error) => return Err(error),
        },
        ProductionWorldSource::LoadExisting => unavailable("The launcher Island is missing."),
        ProductionWorldSource::NewGame { .. } => return Err(unavailable("Use New Game separately from Play")),
    };
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() || saved_headless(&launch) {
        return Err(failure);
    }
    let Some(choice) = choose(&launch, failure, io::stdin().lock(), io::stdout().lock())? else {
        return Ok(None);
    };
    let (summary, runtime, save) = prepare_choice(&mut launch, &choice)?;
    run_prepared_window(&launch, summary, runtime, Some(save)).map(Some)
}

fn prepare_choice(
    launch: &mut ProductionVoxelLaunchConfig,
    choice: &Choice,
) -> Result<(ProductionVoxelLaunchSummary, GpuLiveBrainRuntime, alife_world::PortableSaveFile), GameAppShellError> {
    let loaded = confirm_destination(launch, choice)?;
    let (mut summary, save) = preflight_confirmed_world(launch, loaded)?;
    if summary.ui_settings.playback_mode() == ProductionRunMode::HeadlessMaxSpeed
        || Path::new(&summary.ui_settings.runtime_save_path) != choice.path
    {
        return Err(unavailable("Recovery requires the selected World in a graphical session"));
    }
    summary.ui_settings.selected_stable_id = None;
    summary.ui_settings.follow_selection = false;
    // A managed slot is itself the durable target. Never copy a template or
    // publish a cached runtime over it. Check the full generation again at restore.
    let runtime = restore_production_runtime(&launch.app_launch, &save.config, &summary, Some(&choice.digest))?;
    Ok((summary, runtime, save))
}

#[cfg(test)]
mod tests;
