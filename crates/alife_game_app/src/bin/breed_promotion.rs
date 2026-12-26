//! Explicit local selection. No profile discovery, player saves or writes to
//! the source world. Use a fresh output directory for every named breed.
use alife_core::OrganismId;
use alife_game_app::{inspect_breeding_save, promote_saved_adult};
use std::path::Path;

const USAGE: &str = "breed_promotion inspect SAVE ASSET_ROOT
breed_promotion inspect-epoch SNAPSHOT_DIRECTORY
breed_promotion select SAVE ASSET_ROOT ORGANISM_ID NAME NEW_DIRECTORY VERIFY_SEED
With hot-weight-workbench
breed_promotion diagnose-recovery SAVE ASSET_ROOT ORGANISM_ID
breed_promotion panel CERTIFIED_CURRENT parent|BREED_JSON SLOTS
breed_promotion island CERTIFIED_CURRENT parent|BREED_JSON PUBLIC_SEED TICKS
With gpu-tests
breed_promotion fixture NEW_DIRECTORY";

/// Check the World Epoch publication as a unit. The reviewed roster remains
/// independent of neural eligibility and never chooses an animal for the user.
fn inspect_epoch(root: &Path) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use serde_json::{json, Value};
    use std::fs;
    let read = |path: &Path| -> Result<(Value, String), Box<dyn std::error::Error>> {
        let bytes = fs::read(path)?;
        Ok((serde_json::from_slice(&bytes)?, blake3::hash(&bytes).to_hex().to_string()))
    };
    let save = root.join("save.json");
    let (receipt, receipt_digest) = read(&root.join("receipt.json"))?;
    let (run, run_digest) = read(&root.parent().ok_or("Missing epoch run")?.join("run.json"))?;
    let (roster, roster_digest) = read(&root.join("candidates.json"))?;
    let (lives, observations) = read(&root.join("observations.json"))?;
    let save_digest = blake3::hash(&fs::read(&save)?).to_hex().to_string();
    let mut report = inspect_breeding_save(&save, &root.join("assets"))?;
    if receipt["schema"] != "qualia.world_epoch.snapshot.v1"
        || !receipt["snapshot_reopened"].as_bool().unwrap_or(false)
        || receipt["save_blake3"] != save_digest
        || receipt["run_blake3"] != run_digest
        || receipt["candidates_blake3"] != roster_digest
        || receipt["observations_blake3"] != observations
        || receipt["summary"]["seed"] != report["world_seed"]
        || receipt["summary"]["tick"] != report["tick"]
        || lives["seed"] != report["world_seed"]
        || lives["tick"] != report["tick"]
        || run["schema"] != "qualia.world_epoch.run.v1"
        || run["seed"] != report["world_seed"]
        || run["authority"] != "Gameplay"
        || run["source_checkpoint_sha256"] != alife_game_app::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256
        || roster["save"] != "save.json"
        || roster["asset_root"] != "assets"
        || roster["tick"] != report["tick"]
        || roster["seed"] != report["world_seed"]
        || roster["review_only"] != true
        || roster["promotion_performed"] != false
        || blake3::hash(&fs::read(&save)?).to_hex().as_str() != save_digest
    {
        return Err("World Epoch receipt or source mismatch".into());
    }
    // Only a recorded birth establishes the inherited baseline. Offspring
    // born between publications must not be compared to another animal.
    let start = root.parent().ok_or("Missing epoch run")?.join("00000000");
    let opening = if report["tick"] == 0 {
        Some(report.clone())
    } else if run["start_tick"] == 0 && start.join("save.json").try_exists()? {
        let initial = inspect_breeding_save(&start.join("save.json"), &start.join("assets"))?;
        let (birth_receipt, _) = read(&start.join("receipt.json"))?;
        if initial["world_seed"] != report["world_seed"]
            || initial["tick"] != 0
            || birth_receipt["run_blake3"] != run_digest
            || birth_receipt["save_blake3"] != blake3::hash(&fs::read(start.join("save.json"))?).to_hex().to_string()
        {
            return Err("World Epoch birth baseline changed".into());
        }
        Some(initial)
    } else {
        None
    };
    let residents = report["residents"].as_array_mut().ok_or("Missing native residents")?;
    for r in residents.iter_mut() {
        let key = r["organism_id"].to_string();
        let life = &lives["lives"][&key];
        if life["id"] != r["organism_id"] || life["genome_id"] != r["genome_id"] {
            return Err("World Epoch observations differ from the saved residents".into());
        }
        let at_birth = opening.as_ref().and_then(|initial| {
            initial["residents"].as_array()?.iter().find(|b| {
                b["organism_id"] == r["organism_id"] && r["birth_tick"] == 0 && b["genome_blake3"] == r["genome_blake3"]
            })
        });
        let changed = |layer: &str| {
            at_birth.map(|b| {
                let count = format!("nonzero_{layer}_weights");
                let hash = format!("{layer}_blake3");
                (r[&count] != 0 || b[&count] != 0) && r[&hash] != b[&hash]
            })
        };
        // With a measured zero bank, every nonzero current value is a
        // change. Never infer a count by subtracting two nonzero counts.
        let changes_from_zero = |layer: &str| {
            let count = format!("nonzero_{layer}_weights");
            at_birth.filter(|b| b[&count] == 0).map(|_| r[&count].clone())
        };
        r["learning_evidence"] = json!({
            "physical_sleep_ticks": life["experience"]["sleep_ticks"],
            "physical_sleep_bouts": life["experience"]["sleep_bouts"],
            "meals_after_physical_sleep": life["feeding"]["post_sleep_meals"],
            "nonzero_learning_receipts": life["experience"]["nonzero_learning_receipts"],
            "gpu_cycles_completed": r["gpu_cycles_completed"],
            "gpu_last_trigger": r["gpu_last_trigger"],
            "fast_only": r["fast_only"],
            "nonzero_fast_weights": r["nonzero_fast_weights"],
            "nonzero_lifetime_weights": r["nonzero_lifetime_weights"],
            "birth_anchor": at_birth.and_then(|_| opening.as_ref().map(|b| &b["source_anchor"])),
            "birth_lifetime_blake3": at_birth.map(|b| &b["lifetime_blake3"]),
            "birth_nonzero_lifetime_weights": at_birth.map(|b| &b["nonzero_lifetime_weights"]),
            "birth_nonzero_fast_weights": at_birth.map(|b| &b["nonzero_fast_weights"]),
            "lifetime_changes_from_zero_birth": changes_from_zero("lifetime"),
            "fast_changes_from_zero_birth": changes_from_zero("fast"),
            "lifetime_changed_from_birth": changed("lifetime"),
            "fast_changed_from_birth": changed("fast"),
        });
    }
    let mut reviewed = std::collections::BTreeSet::new();
    for entry in roster["living_adults"].as_array().ok_or("Missing candidate roster")? {
        let id = entry["organism_id"].as_u64().ok_or("Invalid nomination")?;
        let resident = residents.iter().find(|r| r["organism_id"] == id).ok_or("Candidate absent from save")?;
        if !reviewed.insert(id)
            || resident["alive"] != true
            || resident["adult"] != true
            || entry["genome_id"] != resident["genome_id"]
            || entry["lifetime_weights"] != resident["lifetime_weights"]
            || entry["exact_cognitive_state"] != resident["exact_cognitive_state"]
        {
            return Err("World Epoch nomination does not match the saved adult".into());
        }
    }
    let ids = receipt["summary"]["candidates"].as_array().ok_or("Missing reviewed IDs")?;
    if ids.len() != reviewed.len() || !reviewed.iter().all(|id| ids.contains(&json!(id))) {
        return Err("World Epoch reviewed IDs differ from the roster".into());
    }
    report["world_epoch"] = json!({
        "reviewed_ids": reviewed, "receipt_blake3": receipt_digest, "run_blake3": run_digest,
        "save_blake3": save_digest, "candidates_blake3": roster_digest, "observations_blake3": observations,
    });
    Ok(report)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let receipt = match args.as_slice() {
        #[cfg(feature = "hot-weight-workbench")]
        [action, save, assets, id] if action == "diagnose-recovery" => {
            alife_game_app::diagnose_recovery_sleep(Path::new(save), Path::new(assets), OrganismId(id.parse()?))?
        }
        #[cfg(feature = "hot-weight-workbench")]
        [action, parent, subject, slots] if action == "panel" => {
            let path = (subject != "parent").then(|| Path::new(subject));
            alife_game_app::hot_weight_workbench::breed_panel::run(Path::new(parent), path, slots.parse()?)?;
            return Ok(());
        }
        #[cfg(feature = "hot-weight-workbench")]
        [action, parent, subject, seed, ticks] if action == "island" => {
            let path = (subject != "parent").then(|| Path::new(subject));
            alife_game_app::generational_survivor::breed_island::measure(
                Path::new(parent),
                path,
                seed.parse()?,
                ticks.parse()?,
            )?
        }
        #[cfg(feature = "gpu-tests")]
        [action, directory] if action == "fixture" => alife_game_app::create_breeding_fixture(Path::new(directory))?,
        [action] if action == "--help" => {
            println!("{USAGE}");
            return Ok(());
        }
        [action, save, assets] if action == "inspect" => inspect_breeding_save(Path::new(save), Path::new(assets))?,
        [action, snapshot] if action == "inspect-epoch" => inspect_epoch(Path::new(snapshot))?,
        [action, save, assets, id, name, directory, seed] if action == "select" => promote_saved_adult(
            Path::new(save),
            Path::new(assets),
            OrganismId(id.parse()?),
            name,
            Path::new(directory),
            seed.parse()?,
        )?,
        _ => return Err(USAGE.into()),
    };
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

fn main() -> Result<(), String> {
    std::thread::Builder::new()
        .name("breed-promotion".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(|| run().map_err(|error| error.to_string()))
        .map_err(|error| error.to_string())?
        .join()
        .map_err(|_| "breed promotion thread panicked".to_string())?
}
