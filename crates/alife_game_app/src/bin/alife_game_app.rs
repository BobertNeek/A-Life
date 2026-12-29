use std::path::PathBuf;

use alife_game_app::{
    default_environment_manifest_path, default_production_asset_manifest_path, run_production_voxel_frontend_dry_run,
    validate_production_assets, ProductionFrontendProfileId, ProductionVoxelLaunchConfig, PRODUCTION_VOXEL_COMMAND,
};

const VALIDATE_PRODUCTION_ASSETS_COMMAND: &str = "validate-production-assets";
const GPU_CLOSED_LOOP_ACCEPTANCE_COMMAND: &str = "gpu-closed-loop-acceptance";
const GPU_CLOSED_LOOP_SOAK_COMMAND: &str = "gpu-closed-loop-soak";
const GPU_EVIDENCE_VALIDATE_COMMAND: &str = "gpu-evidence-validate";

#[cfg(feature = "gpu-runtime")]
struct GpuAcceptanceCli {
    options: alife_game_app::GpuClosedLoopAcceptanceOptions,
    output: PathBuf,
}

#[cfg(feature = "gpu-tests")]
struct GpuClosedLoopSoakCli {
    options: alife_game_app::GpuClosedLoopSoakOptions,
    output: PathBuf,
}

fn main() {
    if let Err(error) = run(std::env::args().skip(1).collect()) {
        eprintln!("{error}");
        std::process::exit(2);
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let Some((command, rest)) = args.split_first() else {
        return Err(help());
    };
    if command == "--help" || command == "-h" {
        println!("{}", help());
        return Ok(());
    }
    if command == GPU_CLOSED_LOOP_ACCEPTANCE_COMMAND {
        if rest.iter().any(|argument| argument == "--help" || argument == "-h") {
            println!("{}", help());
            return Ok(());
        }
        #[cfg(feature = "gpu-runtime")]
        {
            let parsed = parse_gpu_acceptance(rest)?;
            let receipt = alife_game_app::run_and_write_gpu_closed_loop_acceptance(parsed.options, &parsed.output)
                .map_err(|error| error.to_string())?;
            println!(
                "Slice A GPU evidence class={} backend={} adapter={} ticks={} active_synapses={} readback_bytes={} replay_error={} artifact={} commit={} tree={}",
                receipt.capacity_class,
                receipt.backend_api,
                receipt.adapter_name,
                receipt.requested_ticks,
                receipt.active_synapses,
                receipt.compact_readback_bytes,
                receipt.replay.max_abs_error,
                parsed.output.display(),
                receipt.header.git_commit,
                receipt.header.source_tree_digest,
            );
            return Ok(());
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            return Err(format!("{GPU_CLOSED_LOOP_ACCEPTANCE_COMMAND} requires --features gpu-runtime"));
        }
    }
    if command == GPU_CLOSED_LOOP_SOAK_COMMAND {
        if rest.iter().any(|argument| argument == "--help" || argument == "-h") {
            println!("{}", help());
            return Ok(());
        }
        #[cfg(feature = "gpu-tests")]
        {
            let parsed = parse_gpu_closed_loop_soak(rest)?;
            let receipt = alife_game_app::run_and_write_gpu_closed_loop_soak(parsed.options, &parsed.output)
                .map_err(|error| error.to_string())?;
            println!(
                "Slice D GPU evidence class={} profile={} backend={} adapter={} ticks={} dispatches={} learning_commits={} sleep_cycles={} artifact={} commit={} tree={}",
                receipt.capacity_class_slug,
                receipt.sensor_profile.profile_id.raw(),
                receipt.header.adapter_backend,
                receipt.header.adapter_name,
                receipt.completed_ticks,
                receipt.authoritative_gpu_dispatches,
                receipt.activity.learning_commits,
                receipt.save_restore.sleep_cycles,
                parsed.output.display(),
                receipt.header.common.git_commit,
                receipt.header.common.source_tree_digest,
            );
            return Ok(());
        }
        #[cfg(not(feature = "gpu-tests"))]
        {
            return Err(format!("{GPU_CLOSED_LOOP_SOAK_COMMAND} requires --features gpu-tests"));
        }
    }
    if command == GPU_EVIDENCE_VALIDATE_COMMAND {
        if rest.iter().any(|argument| argument == "--help" || argument == "-h") {
            println!("{}", help());
            return Ok(());
        }
        #[cfg(feature = "gpu-runtime")]
        {
            let (slice_raw, input) = parse_gpu_evidence_validation(rest)?;
            let evidence =
                alife_game_app::validate_gpu_evidence_file(slice_raw, &input).map_err(|error| error.to_string())?;
            let header = evidence.header();
            println!(
                "GPU evidence valid slice={} class={} backend={} adapter={} activity={} artifact_digest={:016x}{:016x}{:016x}{:016x}",
                header.slice_raw,
                evidence.capacity_class(),
                evidence.backend_api(),
                evidence.adapter_name(),
                evidence.activity_count(),
                header.artifact_digest[0],
                header.artifact_digest[1],
                header.artifact_digest[2],
                header.artifact_digest[3],
            );
            return Ok(());
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            return Err(format!("{GPU_EVIDENCE_VALIDATE_COMMAND} requires --features gpu-runtime"));
        }
    }
    if command == VALIDATE_PRODUCTION_ASSETS_COMMAND {
        if !rest.is_empty() {
            return Err(format!("{VALIDATE_PRODUCTION_ASSETS_COMMAND} does not accept options\n{}", help()));
        }
        println!("{}", production_asset_validation_receipt()?);
        #[cfg(feature = "production-voxel-frontend")]
        if alife_game_app::ca12_workspace_root().join("package_metadata.json").is_file() {
            println!("{}", packaged_asset_receipt()?);
        }
        return Ok(());
    }
    if command != PRODUCTION_VOXEL_COMMAND {
        return Err(format!("unknown command: {command}\n{}", help()));
    }
    if rest.iter().any(|argument| argument == "--help" || argument == "-h") {
        println!("{}", help());
        return Ok(());
    }
    // Only the package shortcut's automatic selection can offer another
    // World. Direct CLI invocations, including --resume-seed, stay strict.
    let play = rest.first().is_some_and(|arg| arg == "--play");
    let launch = parse_launch(if play { &rest[1..] } else { rest })?;
    let summary = if play {
        #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
        {
            let Some(summary) =
                alife_game_app::bevy_shell::run_production_voxel_player_window(&launch).map_err(|e| e.to_string())?
            else {
                return Ok(());
            };
            summary
        }
        #[cfg(not(all(feature = "bevy-app", feature = "gpu-runtime")))]
        return Err("Interactive Play requires the GPU frontend".into());
    } else if launch.dry_run {
        run_production_voxel_frontend_dry_run(&launch).map_err(|error| error.to_string())?
    } else {
        run_graphical(&launch)?
    };
    println!(
        "A-Life production voxel profile={} population={} backend={} adapter={} api={} gpu_prereq_ready={} signature={}",
        summary.profile_id.label(),
        summary.effective_population,
        summary.diagnostics.selected_backend,
        summary.diagnostics.adapter_name.as_deref().unwrap_or("unavailable"),
        summary.diagnostics.backend_api.as_deref().unwrap_or("unavailable"),
        summary.diagnostics.authoritative,
        summary.signature_line(),
    );
    Ok(())
}

fn production_asset_validation_receipt() -> Result<String, String> {
    let summary =
        validate_production_assets(default_production_asset_manifest_path()).map_err(|error| error.to_string())?;
    Ok(format!(
        "FVR07 production assets schema={} version={} pack={} manifest={} assets={} generated={} external={} final_art={} committed_bytes={} largest={} signature={}",
        summary.schema,
        summary.schema_version,
        summary.pack_id,
        summary.manifest_path.display(),
        summary.asset_count,
        summary.generated_assets,
        summary.external_assets,
        summary.final_art_entries,
        summary.committed_asset_bytes,
        summary.largest_asset_bytes,
        summary.signature_line(),
    ))
}

#[cfg(feature = "production-voxel-frontend")]
fn packaged_asset_receipt() -> Result<String, String> {
    use bevy_ferracotta::CreatureBlueprintComponent;

    let bundle = alife_game_app::validate_app_bundle_manifest(alife_game_app::default_app_bundle_manifest_path())
        .map_err(|error| error.to_string())?;
    let card = alife_game_app::ca12_workspace_root().join("crates/ferracotta/assets/creatures/Nova.png");
    let mut skin = CreatureBlueprintComponent::from_file(&card)?.blueprint;
    skin.validate().map_err(|error| error.to_string())?;
    if skin.variants.is_none() {
        skin.auto_generate_variants();
        skin.validate().map_err(|error| error.to_string())?;
    }
    Ok(format!("Packaged runtime shaders={} editable_skin={}", bundle.discovered_shader_assets, skin.name))
}

fn parse_launch(args: &[String]) -> Result<ProductionVoxelLaunchConfig, String> {
    let mut manifest = default_environment_manifest_path();
    let mut scenario = None::<String>;
    let mut profile = ProductionFrontendProfileId::default();
    let mut explicit_profile = false;
    let mut population = None;
    let mut resolution = None;
    let mut graphics_backend = if cfg!(windows) { "vulkan" } else { "auto" }.to_string();
    let mut smoke_seconds = None;
    let mut run_mode = None;
    let mut dry_run = false;
    let mut record_performance = false;
    let mut require_gpu = false;
    let mut developer_overlay = false;
    let mut ui_settings_path = None;
    let mut new_game = false;
    let mut resume_seed = None;
    let mut disable_age_death = None;
    let mut founder = None;
    let mut seed = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--manifest" => {
                manifest = PathBuf::from(value(args, index, "--manifest")?);
                index += 2;
            }
            "--scenario" => {
                scenario = Some(value(args, index, "--scenario")?.to_string());
                index += 2;
            }
            "--profile" => {
                profile = ProductionFrontendProfileId::parse(value(args, index, "--profile")?)
                    .map_err(|error| error.to_string())?;
                explicit_profile = true;
                index += 2;
            }
            "--population" => {
                population = Some(
                    value(args, index, "--population")?
                        .parse()
                        .map_err(|_| "--population must be an unsigned integer".to_string())?,
                );
                index += 2;
            }
            "--new-game" => {
                new_game = true;
                index += 1;
            }
            "--resume-seed" => {
                if resume_seed.is_some() {
                    return Err("provide only one --resume-seed".to_string());
                }
                resume_seed = Some(
                    value(args, index, "--resume-seed")?
                        .parse::<u64>()
                        .map_err(|_| "--resume-seed must be an unsigned integer".to_string())?,
                );
                index += 2;
            }
            "--disable-age-death" | "--enable-age-death" => {
                let disabled = args[index] == "--disable-age-death";
                if disable_age_death.is_some_and(|prior| prior != disabled) {
                    return Err("age-death options are mutually exclusive".to_string());
                }
                disable_age_death = Some(disabled);
                index += 1;
            }
            "--founder" => {
                founder = Some(
                    alife_game_app::NewGameFounderSelection::parse(value(args, index, "--founder")?)
                        .map_err(|error| error.to_string())?,
                );
                index += 2;
            }
            "--seed" => {
                seed = Some(
                    value(args, index, "--seed")?
                        .parse::<u64>()
                        .map_err(|_| "--seed must be an unsigned integer".to_string())?,
                );
                index += 2;
            }
            "--resolution" => {
                resolution = Some(parse_resolution(value(args, index, "--resolution")?)?);
                index += 2;
            }
            "--brain-policy" => {
                if value(args, index, "--brain-policy")? != "gpu-required" {
                    return Err("product brain policy must be gpu-required".to_string());
                }
                index += 2;
            }
            "--graphics-backend" => {
                graphics_backend = value(args, index, "--graphics-backend")?.to_string();
                index += 2;
            }
            "--smoke-seconds" => {
                smoke_seconds = Some(
                    value(args, index, "--smoke-seconds")?
                        .parse()
                        .map_err(|_| "--smoke-seconds must be an unsigned integer".to_string())?,
                );
                index += 2;
            }
            "--run-mode" => {
                run_mode = Some(alife_game_app::ProductionRunMode::parse(value(args, index, "--run-mode")?)?);
                index += 2;
            }
            "--ui-settings" => {
                ui_settings_path = Some(PathBuf::from(value(args, index, "--ui-settings")?));
                index += 2;
            }
            "--dry-run" => {
                dry_run = true;
                index += 1;
            }
            "--record-performance" => {
                record_performance = true;
                index += 1;
            }
            "--require-gpu" => {
                require_gpu = true;
                index += 1;
            }
            "--developer-overlay" => {
                developer_overlay = true;
                index += 1;
            }
            unknown => return Err(format!("unknown production option: {unknown}")),
        }
    }
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(&manifest, scenario.as_deref(), profile)
        .map_err(|error| error.to_string())?;
    launch.use_saved_profile_preference = !explicit_profile;
    if founder.is_some() && !new_game {
        return Err("--founder requires --new-game".to_string());
    }
    launch.new_game_founder = founder.unwrap_or_default();
    if disable_age_death.is_some() && !new_game {
        return Err("age-death options require --new-game".to_string());
    }
    launch.disable_age_death = disable_age_death;
    launch.world_source = match (new_game, seed) {
        (true, Some(seed)) if seed != 0 => alife_game_app::ProductionWorldSource::NewGame { seed },
        (true, Some(_)) => return Err("--seed must be nonzero".to_string()),
        (true, None) => return Err("--new-game requires --seed".to_string()),
        (false, Some(_)) => return Err("--seed requires --new-game".to_string()),
        (false, None) => alife_game_app::ProductionWorldSource::LoadExisting,
    };
    launch.population = population;
    if let Some(resolution) = resolution {
        launch.resolution = resolution;
    }
    launch.graphics_backend = graphics_backend;
    launch.smoke_seconds = smoke_seconds;
    launch.run_mode = run_mode;
    launch.dry_run = dry_run;
    launch.owned_world_asset_store = new_game && !dry_run;
    launch.record_performance = record_performance;
    launch.require_gpu = require_gpu;
    launch.developer_overlay = developer_overlay;
    launch.ui_settings_path = ui_settings_path;
    if let Some(seed) = resume_seed {
        launch.resume_island(seed).map_err(|error| error.to_string())?;
    }
    Ok(launch)
}

fn value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str, String> {
    args.get(index + 1).map(String::as_str).ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_resolution(value: &str) -> Result<(u32, u32), String> {
    let (width, height) = value.split_once('x').ok_or_else(|| "--resolution must use WIDTHxHEIGHT".to_string())?;
    let width = width.parse().map_err(|_| "invalid resolution width".to_string())?;
    let height = height.parse().map_err(|_| "invalid resolution height".to_string())?;
    if width == 0 || height == 0 {
        return Err("resolution dimensions must be nonzero".to_string());
    }
    Ok((width, height))
}

#[cfg(feature = "gpu-runtime")]
fn parse_gpu_acceptance(args: &[String]) -> Result<GpuAcceptanceCli, String> {
    let mut capacity = None;
    let mut ticks = None;
    let mut seed = None;
    let mut sensor_profile = None;
    let mut output = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--class" => {
                set_once(
                    &mut capacity,
                    match value(args, index, flag)? {
                        "n512" => alife_core::BrainCapacityClass::n512(),
                        "n1024" => alife_core::BrainCapacityClass::n1024(),
                        "n2048" => alife_core::BrainCapacityClass::n2048(),
                        _ => return Err("--class must be n512, n1024, or n2048".to_string()),
                    },
                    flag,
                )?;
                index += 2;
            }
            "--ticks" => {
                let parsed = value(args, index, flag)?
                    .parse::<u32>()
                    .map_err(|_| "--ticks must be an unsigned integer".to_string())?;
                set_once(&mut ticks, parsed, flag)?;
                index += 2;
            }
            "--seed" => {
                let parsed = value(args, index, flag)?
                    .parse::<u64>()
                    .map_err(|_| "--seed must be an unsigned integer".to_string())?;
                set_once(&mut seed, parsed, flag)?;
                index += 2;
            }
            "--sensor-profile" => {
                let parsed = match value(args, index, flag)? {
                    "privileged-affordance-v1" => alife_core::SensorProfile::PrivilegedAffordanceV1,
                    _ => {
                        return Err("--sensor-profile must be privileged-affordance-v1".to_string());
                    }
                };
                set_once(&mut sensor_profile, parsed, flag)?;
                index += 2;
            }
            "--output" => {
                let parsed = PathBuf::from(value(args, index, flag)?);
                set_once(&mut output, parsed, flag)?;
                index += 2;
            }
            unknown => return Err(format!("unknown GPU acceptance option: {unknown}")),
        }
    }
    Ok(GpuAcceptanceCli {
        options: alife_game_app::GpuClosedLoopAcceptanceOptions {
            capacity: capacity.ok_or_else(|| "--class is required".to_string())?,
            requested_ticks: ticks.ok_or_else(|| "--ticks is required".to_string())?,
            deterministic_seed: seed.ok_or_else(|| "--seed is required".to_string())?,
            sensor_profile: sensor_profile.ok_or_else(|| "--sensor-profile is required".to_string())?,
        },
        output: output.ok_or_else(|| "--output is required".to_string())?,
    })
}

#[cfg(feature = "gpu-tests")]
fn parse_gpu_closed_loop_soak(args: &[String]) -> Result<GpuClosedLoopSoakCli, String> {
    let mut capacity = None;
    let mut ticks = None;
    let mut seed = None;
    let mut sensor_profile = None;
    let mut output = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--class" => {
                set_once(
                    &mut capacity,
                    match value(args, index, flag)? {
                        "n512" => alife_core::BrainCapacityClass::n512(),
                        "n1024" => alife_core::BrainCapacityClass::n1024(),
                        "n2048" => alife_core::BrainCapacityClass::n2048(),
                        _ => return Err("--class must be n512, n1024, or n2048".to_string()),
                    },
                    flag,
                )?;
                index += 2;
            }
            "--ticks" => {
                let parsed = value(args, index, flag)?
                    .parse::<u64>()
                    .map_err(|_| "--ticks must be an unsigned integer".to_string())?;
                set_once(&mut ticks, parsed, flag)?;
                index += 2;
            }
            "--seed" => {
                let parsed = value(args, index, flag)?
                    .parse::<u64>()
                    .map_err(|_| "--seed must be an unsigned integer".to_string())?;
                set_once(&mut seed, parsed, flag)?;
                index += 2;
            }
            "--sensor-profile" => {
                let parsed = match value(args, index, flag)? {
                    "grounded-object-slots-v1" => alife_core::SensorProfile::GroundedObjectSlotsV1,
                    "privileged-affordance-v1" => alife_core::SensorProfile::PrivilegedAffordanceV1,
                    _ => {
                        return Err(
                            "--sensor-profile must be grounded-object-slots-v1 or privileged-affordance-v1".to_string()
                        );
                    }
                };
                set_once(&mut sensor_profile, parsed, flag)?;
                index += 2;
            }
            "--output" => {
                set_once(&mut output, PathBuf::from(value(args, index, flag)?), flag)?;
                index += 2;
            }
            unknown => return Err(format!("unknown GPU soak option: {unknown}")),
        }
    }
    let parsed = GpuClosedLoopSoakCli {
        options: alife_game_app::GpuClosedLoopSoakOptions {
            capacity: capacity.ok_or_else(|| "--class is required".to_string())?,
            sensor_profile: sensor_profile.ok_or_else(|| "--sensor-profile is required".to_string())?,
            completed_ticks: ticks.ok_or_else(|| "--ticks is required".to_string())?,
            deterministic_seed: seed.ok_or_else(|| "--seed is required".to_string())?,
        },
        output: output.ok_or_else(|| "--output is required".to_string())?,
    };
    let expected = parsed.options.artifact_path().map_err(|error| error.to_string())?;
    if parsed.output.file_name() != expected.file_name() {
        return Err("--output filename must match the Slice D profile/class slug".to_string());
    }
    Ok(parsed)
}

#[cfg(feature = "gpu-runtime")]
fn parse_gpu_evidence_validation(args: &[String]) -> Result<(u16, PathBuf), String> {
    let mut slice = None;
    let mut input = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--slice" => {
                let parsed = match value(args, index, flag)? {
                    "a" => alife_game_app::GPU_SLICE_A_RAW,
                    "d" => alife_game_app::GPU_SLICE_D_RAW,
                    _ => return Err("--slice must be a or d".to_string()),
                };
                set_once(&mut slice, parsed, flag)?;
                index += 2;
            }
            "--input" => {
                set_once(&mut input, PathBuf::from(value(args, index, flag)?), flag)?;
                index += 2;
            }
            unknown => return Err(format!("unknown GPU evidence option: {unknown}")),
        }
    }
    Ok((
        slice.ok_or_else(|| "--slice is required".to_string())?,
        input.ok_or_else(|| "--input is required".to_string())?,
    ))
}

#[cfg(feature = "gpu-runtime")]
fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), String> {
    if slot.replace(value).is_some() {
        Err(format!("{flag} may be provided only once"))
    } else {
        Ok(())
    }
}

#[cfg(feature = "bevy-app")]
fn run_graphical(launch: &ProductionVoxelLaunchConfig) -> Result<alife_game_app::ProductionVoxelLaunchSummary, String> {
    alife_game_app::bevy_shell::run_production_voxel_frontend_window(launch).map_err(|error| error.to_string())
}

#[cfg(not(feature = "bevy-app"))]
fn run_graphical(_: &ProductionVoxelLaunchConfig) -> Result<alife_game_app::ProductionVoxelLaunchSummary, String> {
    Err("production window requires the bevy-app feature".to_string())
}

fn help() -> String {
    format!(
        "{PRODUCTION_VOXEL_COMMAND} [--manifest PATH] [--scenario ID] [--resume-seed N | --new-game --seed N [--founder certified-standard2048|certified-hearthkin|certified-bramblekin|builtin-standard2048|builtin-nano512|scaled-choice-nociceptive-v1|n2048:<path>|n2048-experimental:<path>] [--disable-age-death|--enable-age-death]] [--profile PROFILE] [--population N] [--resolution WIDTHxHEIGHT] [--brain-policy gpu-required] [--graphics-backend auto|vulkan|dx12|existing] [--require-gpu] [--ui-settings PATH] [--developer-overlay] [--run-mode 1x|max|headless-max] [--record-performance] [--smoke-seconds N] [--dry-run]\n{VALIDATE_PRODUCTION_ASSETS_COMMAND}\n{GPU_CLOSED_LOOP_ACCEPTANCE_COMMAND} --class n512|n1024|n2048 --ticks N --seed N --sensor-profile privileged-affordance-v1 --output PATH\n{GPU_CLOSED_LOOP_SOAK_COMMAND} --class n512|n1024|n2048 --ticks 10240 --seed N --sensor-profile privileged-affordance-v1|grounded-object-slots-v1 --output PATH\n{GPU_EVIDENCE_VALIDATE_COMMAND} --slice a|d --input PATH\nNew Game enables gradual organ aging. Use --disable-age-death when starting an age-protected world. Loading preserves its saved setting.\nprofiles: MinimumSettings30x30, MinSpecComfort1080p, Balanced1080p, HighSpecScaleUp, ResearchScale"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
    #[test]
    fn packaged_play_rejects_automation_before_admission() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        for mode in ["--dry-run", "--smoke-seconds 5", "--run-mode headless-max", "--record-performance"] {
            let mut args = [PRODUCTION_VOXEL_COMMAND, "--play", "--resume-seed", "21", "--ui-settings"]
                .map(str::to_owned)
                .to_vec();
            args.push(root.path().join("settings.json").display().to_string());
            args.extend(mode.split_whitespace().map(str::to_owned));
            assert!(run(args).unwrap_err().contains("Interactive Play"), "{mode}");
        }
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    }

    #[test]
    fn new_game_defaults_to_two_rival_pairs_without_changing_other_founders() {
        let args = ["--new-game", "--seed", "240824"].map(str::to_string);
        let launch = parse_launch(&args).unwrap();
        assert_eq!(launch.effective_population(), 4);

        let args = ["--new-game", "--seed", "240824", "--founder", "builtin-nano512"].map(str::to_string);
        assert_eq!(parse_launch(&args).unwrap().effective_population(), alife_world::PHASE3_DEFAULT_POPULATION);
    }

    #[test]
    fn production_cli_parses_canonical_new_game() {
        let args = ["--new-game", "--population", "6", "--seed", "240824"].map(str::to_string);

        let launch = parse_launch(&args).unwrap();

        assert!(matches!(launch.world_source, alife_game_app::ProductionWorldSource::NewGame { seed: 240_824 }));
        assert_eq!(launch.effective_population(), 6);
        assert_eq!(launch.disable_age_death, None);
        assert!(!launch.organ_aging_disabled_for_new_game());
        assert_eq!(launch.new_game_founder, alife_game_app::NewGameFounderSelection::CertifiedStandard2048);
        let hearth =
            parse_launch(&["--new-game", "--seed", "240824", "--founder", "certified-hearthkin"].map(str::to_string))
                .unwrap();
        assert_eq!(
            hearth.new_game_founder,
            alife_game_app::NewGameFounderSelection::CertifiedStandard2048Breed(
                alife_world::FoundingChemistryBreed::Hearthkin
            )
        );
        let n512 =
            parse_launch(&["--new-game", "--seed", "240824", "--founder", "builtin-nano512"].map(str::to_string))
                .unwrap();
        assert_eq!(n512.new_game_founder, alife_game_app::NewGameFounderSelection::BuiltinNano512);
        let candidate_args = [
            "--new-game",
            "--population",
            "1",
            "--seed",
            "240824",
            "--founder",
            "scaled-choice-nociceptive-v1",
            "--disable-age-death",
        ]
        .map(str::to_string);
        let candidate = parse_launch(&candidate_args).unwrap();
        assert_eq!(candidate.disable_age_death, Some(true));
        assert!(parse_launch(&["--disable-age-death".to_string()]).is_err());
        assert!(parse_launch(&["--enable-age-death".to_string()]).is_err());
        let enabled =
            parse_launch(&["--new-game", "--seed", "240824", "--enable-age-death"].map(str::to_string)).unwrap();
        assert_eq!(enabled.disable_age_death, Some(false));
        assert!(parse_launch(
            &["--new-game", "--seed", "240824", "--enable-age-death", "--disable-age-death"].map(str::to_string)
        )
        .is_err());
        assert_eq!(candidate.new_game_founder, alife_game_app::NewGameFounderSelection::ScaledChoiceNociceptiveV1);
        assert!(parse_launch(&["--founder", "scaled-choice-nociceptive-v1"].map(str::to_string)).is_err());
        assert!(parse_launch(&["--new-game", "--seed", "240824", "--founder", "unknown"].map(str::to_string)).is_err());
    }

    #[test]
    fn resume_selects_a_canonical_island_and_keeps_the_scenario_assets() {
        let base = parse_launch(&[]).unwrap();
        let launch = parse_launch(
            &["--resume-seed", "240824", "--ui-settings", "spaces here/settings.json"].map(str::to_string),
        )
        .unwrap();
        assert_eq!(launch.world_source, alife_game_app::ProductionWorldSource::Resume { seed: 240824 });
        assert_eq!(launch.app_launch.save_path, PathBuf::from("spaces here/phase3-new-game-240824.json"));
        assert_eq!(launch.app_launch.asset_root, base.app_launch.asset_root);
        assert!(launch.population.is_none());
        assert!(launch.use_saved_profile_preference);
        for invalid in [
            "--resume-seed 0",
            "--resume-seed bad",
            "--resume-seed 12 --resume-seed 34",
            "--resume-seed 12 --new-game --seed 12",
            "--resume-seed 12 --population 4",
            "--resume-seed 12 --founder certified-hearthkin",
        ] {
            assert!(parse_launch(&invalid.split_whitespace().map(str::to_string).collect::<Vec<_>>()).is_err());
        }
    }

    #[test]
    fn production_asset_validation_command_remains_available() {
        let receipt = production_asset_validation_receipt().unwrap();
        assert!(receipt.starts_with("FVR07 production assets"));
        assert!(receipt.contains("assets="));
        assert!(help().contains(VALIDATE_PRODUCTION_ASSETS_COMMAND));
    }

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn packaged_card_and_bundle_are_readable_with_the_game_loaders() {
        assert!(packaged_asset_receipt().unwrap().contains("editable_skin=Nova"));
    }
}
