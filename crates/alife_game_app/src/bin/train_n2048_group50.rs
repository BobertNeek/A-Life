//! Offline GPU continuation for a shared world of fifty organisms.

use alife_game_app as app;
use std::path::PathBuf;

const USAGE: &str = "usage: train_n2048_group50 SOURCE OUTPUT --seed N --seed-history FILE [--decisions 256] [--seed-admission known-exclusions] [--replay-device-mib 512] [--replay-host-mib 8192] [--temperature 1]\n       train_n2048_group50 --validate-source SOURCE";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let first = args.next().ok_or(USAGE)?;
    if first == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    if first == "--validate-source" {
        let source = PathBuf::from(args.next().ok_or(USAGE)?);
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        let r = app::validate_foundation_training_group_source(&source)?;
        println!("{}", serde_json::to_string_pretty(&r)?);
        return Ok(());
    }
    let previous = PathBuf::from(first);
    let output = PathBuf::from(args.next().ok_or(USAGE)?);
    let (mut seed, mut history, mut decisions, mut known) = (None, None, 256, false);
    let (mut device, mut host, mut temperature) = (512_u64, 8192_u64, 1.0);
    while let Some(flag) = args.next() {
        let val = args.next().ok_or("missing option value")?;
        match flag.as_str() {
            "--seed" => seed = Some(val.parse()?),
            "--seed-history" => history = Some(PathBuf::from(val)),
            "--decisions" => decisions = val.parse()?,
            "--seed-admission" if val == "known-exclusions" => known = true,
            "--replay-device-mib" => device = val.parse()?,
            "--replay-host-mib" => host = val.parse()?,
            "--temperature" => temperature = val.parse()?,
            _ => return Err(format!("unknown option {flag}: {USAGE}").into()),
        }
    }
    let mib = |n: u64, msg| n.checked_mul(1024 * 1024).ok_or(msg);
    let receipt = app::run_foundation_training_group(app::FoundationGroupRequest {
        previous: &previous,
        output: &output,
        seed_history: &history.ok_or("--seed-history required")?,
        seed: seed.ok_or("--seed required")?,
        decisions_per_organism: decisions,
        known_exclusions: known,
        replay_device_limit_bytes: mib(device, "device budget overflow")?,
        replay_host_limit_bytes: mib(host, "host budget overflow")?,
        sampling_temperature: temperature,
    })?;
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}
