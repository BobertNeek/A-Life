//! Explicit local selection. No profile discovery, player saves or writes to
//! the source world. Use a fresh output directory for every named breed.
use alife_core::OrganismId;
use alife_game_app::{inspect_breeding_save, promote_saved_adult};
use serde_json::{json, Value};
use std::{fs, path::Path};

type Check<T> = Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "breed_promotion inspect SAVE ASSET_ROOT
breed_promotion inspect-epoch SNAPSHOT_DIRECTORY
breed_promotion select SAVE ASSET_ROOT ORGANISM_ID NAME NEW_DIRECTORY VERIFY_SEED
With hot-weight-workbench
breed_promotion diagnose-recovery SAVE ASSET_ROOT ORGANISM_ID
breed_promotion panel CERTIFIED_CURRENT parent|BREED_JSON SLOTS
breed_promotion island CERTIFIED_CURRENT parent|BREED_JSON PUBLIC_SEED TICKS
With gpu-tests
breed_promotion fixture NEW_DIRECTORY";

fn read(path: &Path) -> Check<(Value, String)> {
    let bytes = fs::read(path)?;
    Ok((serde_json::from_slice(&bytes)?, blake3::hash(&bytes).to_hex().to_string()))
}

fn run_record(root: &Path) -> Check<(Value, String)> {
    let local = root.join("run.json");
    let shared = root.parent().ok_or("Missing snapshot parent")?.join("run.json");
    if !local.try_exists()? {
        return read(&shared);
    }
    let record = read(&local)?;
    if shared.try_exists()? && read(&shared)?.1 != record.1 {
        return Err("Snapshot and parent run records disagree".into());
    }
    Ok(record)
}

// These are declarations in the publication. A continuation's path is never
// opened, and its receipt digest alone cannot prove the previous execution.
fn run_identity(run: &Value, tick: u64) -> Check<Value> {
    let protocol = match (run["schema"].as_str(), run.get("protocol"), run.get("hold_completed")) {
        (Some("qualia.world_epoch.run.v1"), p, h)
            if p.is_none_or(|v| v.as_str() == Some("ordinary")) && h.is_none_or(|v| v.as_bool() == Some(false)) =>
        {
            "ordinary"
        }
        (Some("qualia.world_epoch.run.v2"), Some(p), Some(h))
            if h.as_bool() == Some(true) && matches!(p.as_str(), Some("matched-control" | "rest-onset-v1")) =>
        {
            p.as_str().unwrap()
        }
        _ => return Err("Inconsistent World Epoch protocol".into()),
    };
    blake3::Hash::from_hex(run["executable_blake3"].as_str().ok_or("Missing run executable digest")?)?;
    if !run["hardware"].is_object() {
        return Err("Missing run hardware receipt".into());
    }
    let start = run["start_tick"].as_u64().ok_or("Missing run start")?;
    if start > tick || run["until_tick"].as_u64().is_none_or(|end| end < tick) {
        return Err("Snapshot outside recorded run".into());
    }
    let parent = match run.get("continuation_of") {
        Some(Value::Null) if start == 0 => None,
        Some(value) if value["snapshot"].as_str().is_some_and(|s| !s.is_empty()) => {
            let hash = value["receipt_blake3"].as_str().ok_or("Missing continuation receipt")?;
            blake3::Hash::from_hex(hash)?;
            Some(hash)
        }
        _ => return Err("Missing World Epoch start or continuation record".into()),
    };
    Ok(json!({
        "schema":run["schema"], "declared_protocol":protocol, "hold_completed": protocol != "ordinary", "start_tick":start,
        "resumed":parent.is_some(), "continuation_receipt_blake3":parent,
        "source_revision":run["source_revision"], "executable_blake3":run["executable_blake3"],
        "hardware":run["hardware"], "uninterrupted_history_verified":false,
    }))
}

// Inspection also works without the optional native World Epoch verifier.
// Check the publication metadata here too, and never upgrade legacy declarations.
fn publication(run: &Value, identity: &Value, receipt: &Value, observations: &Value) -> Check<Value> {
    let evidence = match (receipt["schema"].as_str(), run.get("snapshot_schema"), observations.get("execution")) {
        (Some("qualia.world_epoch.snapshot.v1"), None, None) => "legacy-declaration",
        (Some("qualia.world_epoch.snapshot.v2"), Some(schema), Some(execution))
            if schema == &receipt["schema"]
                && run.get("protocol").is_some()
                && run.get("hold_completed").is_some()
                && execution
                    == &json!({
                        "protocol":identity["declared_protocol"], "hold_completed":identity["hold_completed"],
                        "start_tick":identity["start_tick"], "continuation_receipt_blake3":identity["continuation_receipt_blake3"],
                        "run_blake3":receipt["run_blake3"], "save_blake3":receipt["save_blake3"],
                    }) =>
        {
            "bound-segment"
        }
        _ => return Err("Incomplete or mismatched World Epoch execution binding".into()),
    };
    let start = identity["start_tick"].as_u64().ok_or("Missing run start")?;
    let tick = observations["tick"].as_u64().ok_or("Missing snapshot tick")?;
    let (mut living, mut retired) = (0_u64, 0_u64);
    for life in observations["lives"].as_object().ok_or("Missing observed lives")?.values() {
        match life.get("death_tick") {
            Some(Value::Null) => living += 1,
            Some(death) if death.as_u64().is_some_and(|t| t <= tick) => {
                retired += u64::from(death.as_u64().is_some_and(|t| t > start));
            }
            _ => return Err("Missing or invalid death tick".into()),
        }
    }
    if receipt["exact_residents"] != living || receipt["archive_manifests_this_run"] != living + 2 * retired {
        return Err("World Epoch archive inventory mismatch".into());
    }
    Ok(json!({
        "snapshot_schema":receipt["schema"], "protocol_evidence":evidence, "execution":observations["execution"],
        "archive_manifests_this_run":receipt["archive_manifests_this_run"], "deaths_this_run":retired,
    }))
}

fn birth_evidence(resident: &Value, observations: &Value) -> Check<Value> {
    let lives = observations["lives"].as_object().ok_or("Missing observed lives")?;
    let life = lives.get(&resident["organism_id"].to_string()).ok_or("Missing resident life")?;
    let born = resident["birth_tick"].as_u64().ok_or("Missing birth tick")?;
    blake3::Hash::from_hex(life["birth_manifest"].as_str().ok_or("Missing observed birth manifest")?)?;
    if life["id"] != resident["organism_id"]
        || life["genome_id"] != resident["genome_id"]
        || life["lineage_id"] != resident["lineage_id"]
        || life["birth_tick"] != born
        || life["genome_mutations"] != resident["mutation_records"]
        || (!resident["birth_manifest"].is_null() && life["birth_manifest"] != resident["birth_manifest"])
    {
        return Err("Observed birth differs from the saved life".into());
    }
    let parents = life["parents"].as_array().ok_or("Missing observed parents")?;
    if born == 0 {
        if !life["egg"].is_null() || !parents.is_empty() {
            return Err("Unexpected hatch record for an initial founder".into());
        }
    } else {
        // The world removes the egg at hatch. The observation ledger retains
        // its entity ID. The saved child independently retains the parent genomes.
        let egg = life["egg"].as_u64().ok_or("Missing hatch observation")?;
        let genomes = resident["parent_genome_ids"].as_array().ok_or("Missing parent genomes")?;
        let pending = observations["eggs"].as_object().ok_or("Missing egg ledger")?;
        if resident["ordinary_birth"] != true
            || parents.len() != 2
            || parents.len() != genomes.len()
            || egg == 0
            || pending.contains_key(&life["genome_id"].to_string())
            || lives.values().filter(|l| l["egg"] == egg).count() != 1
            || pending.values().any(|e| e == &life["egg"])
        {
            return Err("Inconsistent hatch or parent records".into());
        }
        for (id, genome) in parents.iter().zip(genomes) {
            let parent = lives.get(&id.to_string()).ok_or("Unobserved parent")?;
            if &parent["id"] != id
                || &parent["genome_id"] != genome
                || parent["birth_tick"].as_u64().is_none_or(|t| t >= born)
            {
                return Err("Parent history differs from the inherited genome".into());
            }
        }
    }
    Ok(json!({
        "tick":born, "observed_egg":life["egg"], "observed_parents":parents, "generation":life["generation"],
        "parent_genome_ids":resident["parent_genome_ids"], "manifest":life["birth_manifest"],
        "saved_manifest":resident["birth_manifest"],
    }))
}

/// Check the World Epoch publication as a unit. The reviewed roster remains
/// independent of neural eligibility and never chooses an animal for the user.
fn inspect_epoch(root: &Path) -> Check<Value> {
    let save = root.join("save.json");
    let (receipt, receipt_digest) = read(&root.join("receipt.json"))?;
    let (run, run_digest) = run_record(root)?;
    #[cfg(feature = "world-epoch")]
    if alife_game_app::world_epoch::verify_snapshot(root)? != receipt {
        return Err("World Epoch receipt changed during verification".into());
    }
    let (roster, roster_digest) = read(&root.join("candidates.json"))?;
    let (lives, observations) = read(&root.join("observations.json"))?;
    let mut report = inspect_breeding_save(&save, &root.join("assets"))?;
    let identity = run_identity(&run, report["tick"].as_u64().ok_or("Missing snapshot tick")?)?;
    let save_digest = report["save_blake3"].as_str().ok_or("Missing save digest")?.to_owned();
    let publication = publication(&run, &identity, &receipt, &lives)?;
    if !receipt["snapshot_reopened"].as_bool().unwrap_or(false)
        || receipt["save_blake3"] != save_digest
        || receipt["run_blake3"] != run_digest
        || receipt["candidates_blake3"] != roster_digest
        || receipt["observations_blake3"] != observations
        || receipt["summary"]["seed"] != report["world_seed"]
        || receipt["summary"]["tick"] != report["tick"]
        || lives["seed"] != report["world_seed"]
        || lives["tick"] != report["tick"]
        || report["residents"].as_array().is_none_or(|rows| receipt["exact_residents"] != rows.len())
        || report["test_fixture"] != false
        || report["journal_entries_after_base"] != 0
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
    let run_dir = root.parent().ok_or("Missing epoch run")?;
    let start = run_dir.join("00000000");
    let opening = if identity["resumed"] == true {
        None
    } else if report["tick"] == 0 {
        Some(report.clone())
    } else if run_dir.join("run.json").try_exists()? && start.join("save.json").try_exists()? {
        let initial = inspect_breeding_save(&start.join("save.json"), &start.join("assets"))?;
        let (birth_receipt, _) = read(&start.join("receipt.json"))?;
        #[cfg(feature = "world-epoch")]
        if alife_game_app::world_epoch::verify_snapshot(&start)? != birth_receipt {
            return Err("World Epoch opening changed during verification".into());
        }
        if initial["world_seed"] != report["world_seed"]
            || initial["tick"] != 0
            || run_record(&start)?.1 != run_digest
            || birth_receipt["run_blake3"] != run_digest
            || birth_receipt["save_blake3"] != initial["save_blake3"]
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
        let birth = birth_evidence(r, &lives)?;
        let experience = &life["experience"];
        let detail = &experience["sleep_detail"];
        let at_birth = opening.as_ref().and_then(|initial| {
            initial["residents"]
                .as_array()?
                .iter()
                .find(|b| b["organism_id"] == r["organism_id"] && r["birth_tick"] == 0)
        });
        if r["birth_tick"] == 0
            && opening.is_some()
            && at_birth
                .is_none_or(|b| b["genome_blake3"] != r["genome_blake3"] || b["birth_manifest"] != r["birth_manifest"])
        {
            return Err("Initial founder does not match the opening save".into());
        }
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
            "birth":birth,
            "sleep_detail_from_tick":detail["from_tick"],
            "physical_sleep_ticks":detail["physical_ticks"], "physical_sleep_bouts":detail["physical_bouts"],
            "scheduler_sleep_ticks":detail["scheduler_ticks"],
            "combined_sleep_ticks": experience["sleep_ticks"], "combined_sleep_bouts":experience["sleep_bouts"],
            "meals_after_combined_sleep": life["feeding"]["post_sleep_meals"],
            "nonzero_learning_receipts": experience["nonzero_learning_receipts"],
            "gpu_cycles_completed": r["gpu_cycles_completed"],
            "gpu_last_trigger": r["gpu_last_trigger"],
            "fast_only": r["fast_only"],
            "nonzero_fast_weights": r["nonzero_fast_weights"],
            "nonzero_lifetime_weights": r["nonzero_lifetime_weights"],
            "birth_bank_observed": at_birth.is_some(),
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
        let resident = residents.iter_mut().find(|r| r["organism_id"] == id).ok_or("Candidate absent from save")?;
        let restored = identity["resumed"] == true
            && resident["birth_tick"].as_u64().ok_or("Missing birth tick")?
                <= identity["start_tick"].as_u64().ok_or("Missing run start")?;
        let admission = &entry["birth_manifest_in_this_run"];
        blake3::Hash::from_hex(admission.as_str().ok_or("Missing archive admission manifest")?)?;
        if !reviewed.insert(id)
            || resident["alive"] != true
            || resident["adult"] != true
            || entry["genome_id"] != resident["genome_id"]
            || (!restored && admission != &resident["learning_evidence"]["birth"]["manifest"])
            || entry["sleep"] != resident["native_sleep"]
            || entry["fast_weights"] != resident["fast_weights"]
            || entry["lifetime_weights"] != resident["lifetime_weights"]
            || entry["exact_cognitive_state"] != resident["exact_cognitive_state"]
        {
            return Err("World Epoch nomination does not match the saved adult".into());
        }
        resident["learning_evidence"]["admission"] = json!({"manifest":admission, "on_resume":restored});
    }
    let ids = receipt["summary"]["candidates"].as_array().ok_or("Missing reviewed IDs")?;
    if ids.len() != reviewed.len() || !reviewed.iter().all(|id| ids.contains(&json!(id))) {
        return Err("World Epoch reviewed IDs differ from the roster".into());
    }
    report["world_epoch"] = json!({
        "run":identity, "publication":publication, "native_snapshot_verified":cfg!(feature = "world-epoch"),
        "opening_save_blake3":opening.as_ref().map(|s| &s["save_blake3"]),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_and_portable_run_records_must_agree() -> Check<()> {
        let temp = alife_storage::TemporaryDirectory::new()?;
        let root = temp.path().join("snapshot");
        fs::create_dir(&root)?;
        let parent = temp.path().join("run.json");
        let local = root.join("run.json");
        fs::write(&local, b"{}")?;
        let standalone = run_record(&root)?;
        fs::write(&parent, b"{ }")?;
        assert!(run_record(&root).is_err());
        fs::write(&parent, b"{}")?;
        assert_eq!(run_record(&root)?, standalone);
        fs::remove_file(local)?;
        assert_eq!(run_record(&root)?, standalone);
        Ok(())
    }

    #[test]
    fn legacy_protocol_and_continuations_are_distinct() -> Check<()> {
        let mut run = json!({
            "schema":"qualia.world_epoch.run.v1","start_tick":0,"until_tick":80,"continuation_of":null,
            "executable_blake3":"a".repeat(64),"hardware":{"backend_api":"vulkan"}
        });
        let original = run_identity(&run, 20)?;
        assert_eq!(original["declared_protocol"], "ordinary");
        assert_eq!(original["resumed"], false);
        assert!(run_identity(&run, 81).is_err());
        run["continuation_of"] = json!({"snapshot":"unavailable","receipt_blake3":"b".repeat(64)});
        let continuation = run_identity(&run, 20)?;
        assert_eq!(continuation["resumed"], true);
        assert_eq!(continuation["uninterrupted_history_verified"], false);
        run["protocol"] = json!("rest-onset-v1");
        assert!(run_identity(&run, 20).is_err());
        run["schema"] = json!("qualia.world_epoch.run.v2");
        assert!(run_identity(&run, 20).is_err());
        run["hold_completed"] = json!(true);
        assert_eq!(run_identity(&run, 20)?["declared_protocol"], "rest-onset-v1");
        run["start_tick"] = json!(1);
        run["continuation_of"] = Value::Null;
        assert!(run_identity(&run, 20).is_err());
        Ok(())
    }

    #[test]
    fn legacy_inventory_counts_only_this_segments_retirements() -> Check<()> {
        let mut lives = json!({});
        for id in 1..=48 {
            lives[id.to_string()] = json!({"death_tick":(id <= 24).then_some(id)});
        }
        let observed = json!({"tick":72000,"lives":lives});
        let mut receipt = json!({"schema":"qualia.world_epoch.snapshot.v1",
            "exact_residents":24,"archive_manifests_this_run":72});
        let run = json!({});
        let initial = json!({"start_tick":0});
        assert_eq!(publication(&run, &initial, &receipt, &observed)?["protocol_evidence"], "legacy-declaration");
        receipt["archive_manifests_this_run"] = json!(24);
        assert!(publication(&run, &initial, &receipt, &observed).is_err());
        assert_eq!(publication(&run, &json!({"start_tick":24}), &receipt, &observed)?["deaths_this_run"], 0);
        assert!(publication(&run, &json!({"start_tick":23}), &receipt, &observed).is_err());
        Ok(())
    }

    #[test]
    fn inspection_rejects_relabelled_or_partial_bound_observations() -> Check<()> {
        let run =
            json!({"snapshot_schema":"qualia.world_epoch.snapshot.v2", "protocol":"ordinary","hold_completed":false});
        let identity = json!({"start_tick":0,"declared_protocol":"ordinary","hold_completed":false,
            "continuation_receipt_blake3":null});
        let receipt = json!({"schema":run["snapshot_schema"], "run_blake3":"run", "save_blake3":"save",
            "archive_manifests_this_run":0,"exact_residents":0});
        let mut observations = json!({"lives":{},"tick":0});
        assert!(publication(&run, &identity, &receipt, &observations).is_err());
        observations["execution"] = json!({"protocol":"ordinary","hold_completed":false,"start_tick":0,
            "continuation_receipt_blake3":null,"run_blake3":"run","save_blake3":"save"});
        assert_eq!(publication(&run, &identity, &receipt, &observations)?["protocol_evidence"], "bound-segment");
        observations["execution"]["protocol"] = json!("matched-control");
        assert!(publication(&run, &identity, &receipt, &observations).is_err());
        Ok(())
    }

    #[test]
    fn observed_hatch_must_match_the_saved_child_and_parent_genomes() -> Check<()> {
        let child = json!({"organism_id":3,"birth_tick":10,"birth_manifest":"c".repeat(64),
            "lineage_id":5,"genome_id":30,"mutation_records":1,"ordinary_birth":true,"parent_genome_ids":[10,20]});
        let observations = json!({"eggs":{},"lives":{
            "1":{"id":1,"genome_id":10,"birth_tick":0},
            "2":{"id":2,"genome_id":20,"birth_tick":0},
            "3":{"id":3,"genome_id":30,"lineage_id":5,"birth_tick":10,"birth_manifest":"c".repeat(64),
                 "genome_mutations":1,"egg":75,"parents":[1,2]}
        }});
        assert_eq!(birth_evidence(&child, &observations)?["observed_egg"], 75);
        for (path, replacement) in [
            ("/lives/3/birth_manifest", json!("d".repeat(64))),
            ("/lives/3/egg", Value::Null),
            ("/lives/3/birth_tick", json!(11)),
            ("/lives/3/parents", json!([2, 1])),
            ("/lives/2/genome_id", json!(21)),
            ("/eggs", json!({"31":75})),
        ] {
            let mut changed = observations.clone();
            *changed.pointer_mut(path).unwrap() = replacement;
            assert!(birth_evidence(&child, &changed).is_err(), "{path}");
        }
        Ok(())
    }
}
