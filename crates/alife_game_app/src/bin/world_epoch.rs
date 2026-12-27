//! Run one unattended, GPU-authoritative sanctuary, isolated from player profiles.
use std::path::PathBuf;

use alife_game_app::world_epoch::{run_with_options, verify_snapshot, Protocol, Start};

const USAGE: &str = "world_epoch new <seed> <new-directory> <until-tick> <snapshot-every> [--sleep-arm matched-control|rest-onset-v1] [--reclaim-work]\n\
                     world_epoch resume <snapshot-directory> <new-directory> <until-tick> <snapshot-every> [--sleep-arm matched-control|rest-onset-v1] [--reclaim-work]\n\
                     world_epoch verify <snapshot-directory>";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    std::thread::Builder::new()
        .name("world-epoch".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || execute(&args).map_err(|err| err.to_string()))?
        .join()
        .map_err(|_| "world epoch worker panicked")??;
    Ok(())
}

fn execute(args: &[std::ffi::OsString]) -> Result<(), Box<dyn std::error::Error>> {
    if let [mode, source] = args {
        if mode == "verify" {
            println!("{}", verify_snapshot(std::path::Path::new(source))?);
            return Ok(());
        }
    }
    let (args, reclaim_work) = match args {
        [base @ .., flag] if flag == "--reclaim-work" => (base, true),
        _ => (args, false),
    };
    let (args, protocol) = match args {
        [base @ .., flag, mode] if flag == "--sleep-arm" => {
            let protocol = match mode.to_str() {
                Some("matched-control") => Protocol::MatchedControl,
                Some("rest-onset-v1") => Protocol::RestOnsetV1,
                _ => return Err(USAGE.into()),
            };
            (base, protocol)
        }
        _ => (args, Protocol::Ordinary),
    };
    let [mode, source, destination, until, interval] = args else {
        return Err(USAGE.into());
    };
    let number = |s: &std::ffi::OsString| -> Result<u64, &'static str> {
        s.to_str().and_then(|n| n.parse::<u64>().ok()).filter(|&n| n != 0).ok_or(USAGE)
    };
    let start = match mode.to_str() {
        Some("new") => Start::New(number(source)?),
        Some("resume") => Start::Resume(PathBuf::from(source)),
        _ => return Err(USAGE.into()),
    };
    let (output, until, interval) = (PathBuf::from(destination), number(until)?, number(interval)?);
    run_with_options(start, &output, until, interval, protocol, reclaim_work)
}
