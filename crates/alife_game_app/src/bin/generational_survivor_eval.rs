//! CLI graduation runner for the Multi-Creature Generational Survivor Loop.
//!
//! Runs a real saved `N2048` `.alife-checkpoint` on a multi-creature cohort in
//! `HeadlessWorld` (`island` or `gardens`) with zero teacher intervention and
//! emits a structured JSON graduation report.

use std::{ffi::OsString, path::PathBuf};

use alife_game_app::generational_survivor::{
    run_generational_survivor_eval, ExecutionBackendMode, GenerationalHabitat, GenerationalSurvivorConfig,
};

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "\
Usage: generational_survivor_eval --checkpoint <PATH> [OPTIONS]

Evaluates a real N2048 .alife-checkpoint on a multi-creature generational cohort
in HeadlessWorld with zero teacher intervention and emits structured JSON.

Required:
  --checkpoint <PATH>      Path to an N2048 .alife-checkpoint (read-only)

Options:
  --founders <N>           Founding cohort size in 2..=8 (default: 4)
  --adult-founders         Start founders at maturity for a reproduction test. No graduation.
  --natural-supplies       Leave food and toy placement and renewal entirely to the Island.
  --hatch-limit <N>        Island living population limit for new hatches (0 pauses hatching)
  --no-mutations           Keep parental recombination without new mutations (Island only).
  --guided-evolution       Check changed inherited circuits during pregnancy. Research only, no graduation.
  --observe-learning       Report per-creature waking updates from committed GPU receipts.
  --stall-control <DIR>    Create a new directory for wait/stop decisions on GPU save timeouts.
  --ticks <T>              Simulation horizon in world ticks (default: 6000)
  --seed <S>               Deterministic world/founder seed (default: 2026120901)
  --habitat <island|gardens>
                           World habitat mode (default: island)
  --out <JSON_PATH>        Optional path to write the JSON report (isolated from checkpoint dir)
  --cpu                    Opt-in explicit CPU backend (requires --features cpu-training;
                           results are explicitly labeled cpu_opt_in)

Graduation Threshold Overrides (all optional):
  --min-gen2-born <N>      Minimum Gen 2 births required (default: 2)
  --min-gen2-matured <N>   Minimum Gen 2 adults matured (default: 1)
  --min-gen3-born <N>      Minimum Gen 3 births required (default: 1)
  --min-alive-end <N>      Minimum living creatures at end (default: 2)
  --min-max-gen <N>        Minimum max generation reached (default: 3)
  -h, --help               Print this help message
";

struct CliArgs {
    config: GenerationalSurvivorConfig,
    out_path: Option<PathBuf>,
}

fn next_value(iter: &mut impl Iterator<Item = OsString>, flag: &str) -> Result<OsString, Error> {
    iter.next().filter(|value| !value.is_empty()).ok_or_else(|| format!("missing value for {flag}\n\n{USAGE}").into())
}

fn parse_str(value: OsString, flag: &str) -> Result<String, Error> {
    value.into_string().map_err(|_| format!("non-UTF-8 value for {flag}").into())
}

fn parse_args() -> Result<Option<CliArgs>, Error> {
    let mut iter = std::env::args_os().skip(1);
    let mut checkpoint: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut founders: Option<u16> = None;
    let mut adult_founders = false;
    let mut natural_supplies = false;
    let mut mutations_disabled = false;
    let mut guided_evolution = false;
    let mut observe_learning = false;
    let mut hatch_limit = None;
    let mut stall_control = None;
    let mut ticks: Option<u64> = None;
    let mut seed: Option<u64> = None;
    let mut habitat = GenerationalHabitat::Island;
    let mut backend = ExecutionBackendMode::GpuAuthoritative;
    let mut thresholds = alife_game_app::generational_survivor::GraduationThresholds::default();

    while let Some(arg) = iter.next() {
        let flag = arg.to_str().ok_or_else(|| format!("non-UTF-8 argument\n\n{USAGE}"))?;
        match flag {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(None);
            }
            "--checkpoint" => {
                checkpoint = Some(PathBuf::from(next_value(&mut iter, "--checkpoint")?));
            }
            "--adult-founders" => adult_founders = true,
            "--natural-supplies" => natural_supplies = true,
            "--hatch-limit" => {
                let raw = parse_str(next_value(&mut iter, "--hatch-limit")?, "--hatch-limit")?;
                hatch_limit = Some(raw.parse().map_err(|_| format!("invalid --hatch-limit {raw:?}"))?);
            }
            "--no-mutations" => mutations_disabled = true,
            "--guided-evolution" => guided_evolution = true,
            "--observe-learning" => observe_learning = true,
            "--stall-control" => {
                stall_control = Some(PathBuf::from(next_value(&mut iter, "--stall-control")?));
            }
            "--founders" => {
                let raw = parse_str(next_value(&mut iter, "--founders")?, "--founders")?;
                founders = Some(raw.parse()?);
            }
            "--ticks" => {
                let raw = parse_str(next_value(&mut iter, "--ticks")?, "--ticks")?;
                ticks = Some(raw.parse()?);
            }
            "--seed" => {
                let raw = parse_str(next_value(&mut iter, "--seed")?, "--seed")?;
                seed = Some(raw.parse()?);
            }
            "--habitat" => {
                let raw = parse_str(next_value(&mut iter, "--habitat")?, "--habitat")?;
                habitat = match raw.as_str() {
                    "island" => GenerationalHabitat::Island,
                    "gardens" => GenerationalHabitat::Gardens,
                    other => {
                        return Err(format!("unsupported --habitat '{other}' (expected island|gardens)").into());
                    }
                };
            }
            "--out" => {
                out_path = Some(PathBuf::from(next_value(&mut iter, "--out")?));
            }
            "--cpu" => {
                backend = ExecutionBackendMode::CpuOptIn;
            }
            "--min-gen2-born" => {
                let raw = parse_str(next_value(&mut iter, "--min-gen2-born")?, "--min-gen2-born")?;
                thresholds.min_gen2_born = raw.parse()?;
            }
            "--min-gen2-matured" => {
                let raw = parse_str(next_value(&mut iter, "--min-gen2-matured")?, "--min-gen2-matured")?;
                thresholds.min_gen2_matured = raw.parse()?;
            }
            "--min-gen3-born" => {
                let raw = parse_str(next_value(&mut iter, "--min-gen3-born")?, "--min-gen3-born")?;
                thresholds.min_gen3_born = raw.parse()?;
            }
            "--min-alive-end" => {
                let raw = parse_str(next_value(&mut iter, "--min-alive-end")?, "--min-alive-end")?;
                thresholds.min_alive_at_end = raw.parse()?;
            }
            "--min-max-gen" => {
                let raw = parse_str(next_value(&mut iter, "--min-max-gen")?, "--min-max-gen")?;
                thresholds.min_max_generation_reached = raw.parse()?;
            }
            other => {
                return Err(format!("unknown argument '{other}'\n\n{USAGE}").into());
            }
        }
    }

    let checkpoint_path = checkpoint.ok_or_else(|| format!("--checkpoint <PATH> is required\n\n{USAGE}"))?;
    let mut config = GenerationalSurvivorConfig::new(checkpoint_path);
    if let Some(value) = founders {
        config.founders = value;
    }
    if let Some(value) = ticks {
        config.ticks = value;
    }
    if let Some(value) = seed {
        config.seed = value;
    }
    config.habitat = habitat;
    config.adult_founders = adult_founders;
    config.natural_supplies = natural_supplies;
    config.mutations_disabled = mutations_disabled;
    config.guided_evolution = guided_evolution;
    config.observe_learning = observe_learning;
    config.hatch_limit = hatch_limit;
    config.stall_control = stall_control;
    config.backend = backend;
    config.thresholds = thresholds;

    Ok(Some(CliArgs { config, out_path }))
}

fn main() -> Result<(), Error> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };

    // Guard against writing report output into the read-only checkpoint directory.
    let resolved_out = if let Some(out) = &cli.out_path {
        let canonical_ckpt = cli.config.checkpoint_path.canonicalize()?;
        let protected = canonical_ckpt.parent().map(std::path::Path::to_path_buf).into_iter().collect::<Vec<_>>();
        Some(alife_training::resolve_isolated_training_output(out, protected.iter().map(PathBuf::as_path))?)
    } else {
        None
    };

    let config = cli.config;
    let report = std::thread::Builder::new()
        .name("generational-survivor-eval".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || run_generational_survivor_eval(&config).map_err(|e| e.to_string()))?
        .join()
        .map_err(|_| "generational survivor evaluation worker panicked")??;

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(out) = resolved_out {
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        alife_storage::write(&out, format!("{json}\n"))?;
    }
    println!("{json}");
    Ok(())
}
