//! Device-free legacy export and single-current checkpoint admission.

use alife_game_app as app;
use alife_training::{CheckpointSeedsV1, CurrentTrainingCheckpointV1};
use std::{fs::OpenOptions, io::Write, path::Path};

const USAGE: &str = "export_native_training_handoff SOURCE NEW_OUTPUT\n  --inspect-current FILE\n  --export-current-actor CURRENT NEW_DIRECTORY\n  --inspect-native-frontier SOURCE --expected-policy POLICY\n  --import-current LEGACY_SOURCE SEEDS_JSON NEW_FILE\n  --reserve-current CURRENT FIRST LAST NEW_FILE\n  --consume-current CURRENT SEED NEW_FILE\n  --advance-current CURRENT EPISODE NEW_FILE\n  --extract-current-life CURRENT NEW_DIRECTORY\n  --check-new-life TERMINAL_CURRENT NEW_WORLD_SEED NEW_ORGANISM_ID\n  --check-new-life-retained-neural TERMINAL_CURRENT NEW_WORLD_SEED NEW_ORGANISM_ID\n  --begin-new-life-retained-neural TERMINAL_CURRENT NEW_WORLD_SEED NEW_ORGANISM_ID NEW_DIRECTORY\n  --begin-new-life TERMINAL_CURRENT NEW_WORLD_SEED NEW_ORGANISM_ID NEW_DIRECTORY (GPU initialization, no training)\n  --begin-training-attempt TERMINAL_CURRENT ATTEMPT_NONCE NEW_FILE\nNew-life initialization explicitly requires the native GPU; it performs no world ticks or training. Other commands are device-free. New outputs must not exist. Actor export is for fresh-founder probes, not same-individual continuation.";

fn p(s: &str) -> &Path {
    Path::new(s)
}

fn write_new(path: &str, ckpt: &CurrentTrainingCheckpointV1) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let bytes = ckpt.encode()?;
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    // No replacement here: the run-scoped publisher owns atomic publication.
    app::inspect_current_training_checkpoint(p(path))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let strs: Vec<&str> = args.iter().map(String::as_str).collect();
    let read = |path: &str| app::read_current_training_checkpoint(p(path));
    let report = match strs.as_slice() {
        ["--help"] => {
            println!("{USAGE}");
            return Ok(());
        }
        ["--inspect-current", path] => app::inspect_current_training_checkpoint(p(path))?,
        ["--export-current-actor", path, out] => app::export_current_actor_asset(p(path), p(out))?,
        ["--check-new-life", path, seed, id] => {
            app::check_new_individual_training_life(p(path), seed.parse()?, id.parse()?)?
        }
        ["--check-new-life-retained-neural", path, seed, id] => {
            app::check_new_individual_retained_neural(p(path), seed.parse()?, id.parse()?)?
        }
        ["--begin-new-life-retained-neural", path, seed, id, out] => {
            let (s, i) = (seed.parse()?, id.parse()?);
            app::begin_new_individual_training_life_with_retained_neural(p(path), s, i, p(out))?
        }
        ["--begin-new-life", path, seed, id, out] => {
            app::begin_new_individual_training_life(p(path), seed.parse()?, id.parse()?, p(out))?
        }
        ["--begin-training-attempt", path, nonce, out] => {
            app::resolve_current_training_destination(p(path), p(out))?;
            let source = std::fs::read(path)?;
            let branch = read(path)?.begin_training_attempt_from_terminal(&source, nonce.parse()?)?;
            // The source is immutable, and a branch operation never reserves or
            // consumes a seed. The ordinary Native WAL owns real dispatch.
            if std::fs::read(path)? != source {
                return Err("terminal source changed during branch admission".into());
            }
            write_new(out, &branch)?;
            if std::fs::read(path)? != source {
                return Err("terminal source changed after create-new branch admission".into());
            }
            let mut report = app::inspect_current_training_checkpoint(p(out))?;
            report["kind"] = "explicit-preterminal-training-branch-created-v1".into();
            report["source_unchanged"] = true.into();
            report["seeds_modified"] = false.into();
            report["private_state_modified"] = false.into();
            report
        }
        ["--inspect-native-frontier", src, "--expected-policy", pol] => {
            app::inspect_native_training_frontier(p(src), pol.parse()?)?
        }
        ["--import-current", src, seeds, out] => {
            app::resolve_current_training_destination(p(src), p(out))?;
            let meta: CheckpointSeedsV1 = serde_json::from_slice(&std::fs::read(seeds)?)?;
            let ckpt = app::migrate_current_training_checkpoint(p(src), meta)?;
            write_new(out, &ckpt)?
        }
        ["--check-current-destination", src, out] => {
            let output = app::resolve_current_training_destination(p(src), p(out))?;
            serde_json::json!({"output":output,"neural_execution":false,"weights_modified":false})
        }
        ["--reserve-current", path, first, last, out] => {
            let mut ckpt = read(path)?;
            ckpt.seeds.reserve(first.parse()?, last.parse()?)?;
            write_new(out, &ckpt)?
        }
        ["--check-current-allocation", path, first, last] => {
            let mut ckpt = read(path)?;
            ckpt.seeds.reserve(first.parse()?, last.parse()?)?;
            serde_json::json!({"valid":true,"neural_execution":false,"weights_modified":false})
        }
        ["--consume-current", path, seed, out] => {
            let mut ckpt = read(path)?;
            ckpt.seeds.consume(seed.parse()?)?;
            write_new(out, &ckpt)?
        }
        ["--extract-current-life", path, out] => {
            app::extract_current_training_life(p(path), p(out))?;
            serde_json::json!({"extracted":true,"neural_execution":false})
        }
        ["--advance-current", path, src, out] => {
            let ckpt = app::advance_current_training_checkpoint(&read(path)?, p(src))?;
            write_new(out, &ckpt)?
        }
        [src, out] if !src.starts_with('-') => {
            let binding = app::export_native_training_handoff(p(src), p(out))?;
            println!("{}", serde_json::to_string_pretty(&binding)?);
            return Ok(());
        }
        _ => return Err(USAGE.into()),
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
