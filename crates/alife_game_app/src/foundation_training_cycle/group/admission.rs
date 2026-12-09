//! Read-only seed admission. A lack of historical evidence never becomes freshness.
use super::super::Result;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

/// The receipt name is part of the exact source hash contract; ambiguity is an error.
pub(super) fn source_name(previous: &Path) -> Result<&'static str> {
    let names = ["cycle.json", "group50.json", "cpu-cycle.json"]
        .into_iter()
        .filter(|name| previous.join(name).is_file())
        .collect::<Vec<_>>();
    match names.as_slice() {
        [name] => Ok(*name),
        [] => Err("source has no native training receipt".into()),
        _ => Err("source has ambiguous training receipt domains".into()),
    }
}

pub(super) fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Return only ancestry links whose embedded receipt matches its pinned bytes.
/// Existing native writers use serde JSON pretty/compact, optionally newline.
/// Exact retained source bytes also admit other source formatting at the root.
fn verified_source_links(previous: &Path) -> Result<Value> {
    let receipt_name = source_name(previous)?;
    if receipt_name == "cycle.json" {
        return Ok(Value::Null);
    }
    let (_, native) = read(&previous.join(receipt_name))?;
    let lineage = alife_training::native_receipt::Lineage::load(&native, previous)?;
    if let Some(error) = lineage.legacy_proof_error {
        return Err(error.into());
    }
    Ok(lineage.terminal_proof.unwrap_or(Value::Null))
}

// Reuse the accepted read-only recovery reconciliation, including its Python
// canonical ledger hashing and surviving accepted/abandoned attempt checks.
// This calls no plan/reservation/runner function and suppresses bytecode writes.
fn mixed_lane_admission(
    history: &Path,
    lane: &Path,
    previous: &Path,
    history_sha256: &str,
    known: bool,
) -> Result<()> {
    let root = std::process::Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    if !root.status.success() {
        return Err("mixed-lane admission requires the qualified source checkout".into());
    }
    let root = PathBuf::from(std::str::from_utf8(&root.stdout)?.trim());
    if !root.join("scripts/run_mixed_care_serial.py").is_file() {
        return Err("mixed-lane admission requires the accepted recovery validator".into());
    }
    let verified_links = match verified_source_links(previous) {
        Ok(link) => json!({"link":link,"error":null}),
        Err(error) => json!({"link":null,"error":error.to_string()}),
    };
    let output = std::process::Command::new("python")
        .args([
            "-B",
            "-c",
            r#"
import pathlib, sys, json, hashlib
sys.path.insert(0, str(pathlib.Path.cwd() / "scripts"))
import run_mixed_care_serial as mixed
document, digest = mixed.load(pathlib.Path(sys.argv[1]))
mixed.require(digest == sys.argv[3], "group history changed during recovery validation")
ledger = pathlib.Path(sys.argv[2]) / mixed.LEDGER
if sys.argv[5] == "known-exclusions":
    mixed.recovery_attestation(document, ledger)
runs = mixed.read_ledger(ledger)["runs"] if ledger.exists() else []
if sys.argv[5] == "known-exclusions":
    mixed.reconcile_prior_runs(document, runs)
if runs:
    prior = runs[-1]
    mixed.require(not any(a["status"] == "pending" for a in prior["attempts"]),
                  "prior mixed attempt is uncertain; reconcile it before group allocation")
    accepted = [a for a in prior["attempts"] if a["status"] == "accepted"]
    latest = pathlib.Path(accepted[-1]["directory"] if accepted else prior["plan"]["source"]).resolve()
    expected = accepted[-1]["sha256"] if accepted else prior["plan"]["source_sha256"]
    expected = {name: expected[name] for name in mixed.FILES}
    previous = pathlib.Path(sys.argv[4])
    # Rust canonicalization uses the Windows extended-length namespace. Compare
    # filesystem identity so ordinary and verbatim spellings share one lineage.
    matches = document["source_sha256"] == expected and previous.samefile(latest)
    if not matches:
        expected_link = hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        proof = json.loads(sys.argv[6])
        mixed.require(proof["error"] is None, proof["error"] or "invalid training ancestry")
        link = proof["link"] or {}
        latest_receipt, latest_receipt_hash = mixed.inspector_io.load_json(latest / "cycle.json", mixed.seeds.MAX_DOCUMENT_BYTES)
        matches = (link.get("pin_set_sha256") == expected_link
                   and latest_receipt_hash == expected["cycle.json"]
                   and link.get("terminal_native_receipt") == latest_receipt)
    mixed.require(matches, "group source does not descend from the latest surviving mixed checkpoint")
"#,
        ])
        .arg(history.canonicalize()?)
        .arg(std::path::absolute(lane)?)
        .arg(history_sha256)
        .arg(previous.canonicalize()?)
        .arg(if known { "known-exclusions" } else { "strict" })
        .arg(serde_json::to_string(&verified_links)?)
        .current_dir(root)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "mixed-lane recovery/lineage admission failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(())
}

#[cfg(feature = "cpu-training")]
pub(super) fn verify_recovery(previous: &Path, history: &Path, lane: &Path) -> Result<()> {
    let (bytes, _) = read(history)?;
    mixed_lane_admission(history, lane, previous, &hash(&bytes), true)
}

pub(super) fn read(path: &Path) -> Result<(Vec<u8>, Value)> {
    Ok(alife_training::native_receipt::read(path)?)
}

fn exclusions(value: &Value, seed: u64, assessment: bool) -> Result<()> {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                // Assessment may replay explicitly held-out seeds across arms;
                // all training/consumed/world-seed evidence remains exclusionary.
                if assessment && key == "assessment_seed" {
                    value
                        .as_u64()
                        .filter(|seed| *seed > 0)
                        .ok_or("assessment seed declaration must be a positive scalar")?;
                    continue;
                }
                if key.ends_with("seed_ranges")
                    || key.ends_with("seed_range")
                    || key == "seed_range"
                {
                    let values = value.as_array().ok_or("invalid seed range evidence")?;
                    if values.len() > 100_000 {
                        return Err("seed ranges exceed bounded entry count".into());
                    }
                    let pairs: Vec<&Value> = if values.first().is_some_and(Value::is_u64) {
                        vec![value]
                    } else {
                        values.iter().collect()
                    };
                    for pair in pairs {
                        let pair = pair.as_array().ok_or("invalid excluded seed interval")?;
                        let [first, last] = pair.as_slice() else {
                            return Err("invalid excluded seed interval".into());
                        };
                        let first = first
                            .as_u64()
                            .filter(|v| *v > 0)
                            .ok_or("invalid excluded seed")?;
                        let last = last
                            .as_u64()
                            .filter(|v| *v >= first)
                            .ok_or("invalid excluded seed")?;
                        if (first..=last).contains(&seed) {
                            return Err("group seed overlaps a known exclusion".into());
                        }
                    }
                } else if key == "assessment_seeds" {
                    for value in value.as_array().ok_or("invalid assessment seed evidence")? {
                        let declared = value.as_u64().ok_or("invalid assessment seed")?;
                        if !assessment && declared == seed {
                            return Err("group seed overlaps a known assessment".into());
                        }
                    }
                } else if matches!(
                    key.as_str(),
                    "seed" | "source_seed" | "world_seed" | "assessment_seed"
                ) && value.as_u64() == Some(seed)
                {
                    return Err("group seed is a disclosed historical retry; new group admission rejects reuse".into());
                } else {
                    exclusions(value, seed, assessment)?;
                }
            }
        }
        Value::Array(values) => {
            for value in values {
                exclusions(value, seed, assessment)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // bounded import state plus assessment role
fn import(
    path: &Path,
    expected_sha256: &str,
    seed: u64,
    seen: &mut BTreeSet<PathBuf>,
    records: &mut Vec<Value>,
    depth: usize,
    bytes_total: &mut u64,
    assessment: bool,
) -> Result<()> {
    if depth > 8 || records.len() >= 128 {
        return Err("seed evidence import budget exceeded".into());
    }
    let path = path.canonicalize()?;
    if !seen.insert(path.clone()) {
        return Err("duplicate/cyclic seed evidence import".into());
    }
    let (bytes, document) = read(&path)?;
    let sha256 = hash(&bytes);
    if sha256 != expected_sha256 {
        return Err("seed evidence import changed".into());
    }
    *bytes_total = bytes_total
        .checked_add(bytes.len() as u64)
        .ok_or("seed evidence byte count overflow")?;
    if *bytes_total > 64 * 1024 * 1024 {
        return Err("aggregate seed evidence exceeds64 MiB".into());
    }
    if document["schema"] != 1 {
        return Err("seed evidence requires schema 1".into());
    }
    exclusions(&document, seed, assessment)?;
    if let Some(imports) = document.get("imports") {
        for item in imports.as_array().ok_or("invalid seed evidence imports")? {
            let child = Path::new(item["path"].as_str().ok_or("missing seed import path")?);
            let child = if child.is_absolute() {
                child.to_owned()
            } else {
                path.parent().unwrap().join(child)
            };
            import(
                &child,
                item["sha256"]
                    .as_str()
                    .ok_or("missing seed import digest")?,
                seed,
                seen,
                records,
                depth + 1,
                bytes_total,
                assessment,
            )?;
        }
    }
    records.push(json!({"path":path,"sha256":sha256,"document":document}));
    Ok(())
}

pub(super) fn admit(
    previous: &Path,
    history: &Path,
    output: &Path,
    seed: u64,
    known_exclusions: bool,
) -> Result<Value> {
    admit_with_lane_snapshots(
        previous,
        history,
        output,
        seed,
        known_exclusions,
        false,
        false,
    )
}

#[cfg(feature = "cpu-training")]
pub(super) fn admit_collection(
    previous: &Path,
    history: &Path,
    output: &Path,
    seed: u64,
    known_exclusions: bool,
) -> Result<Value> {
    admit_with_lane_snapshots(
        previous,
        history,
        output,
        seed,
        known_exclusions,
        true,
        false,
    )
}

#[cfg(feature = "cpu-training")]
pub(super) fn admit_assessment(
    previous: &Path,
    history: &Path,
    output: &Path,
    seed: u64,
    known_exclusions: bool,
) -> Result<Value> {
    admit_with_lane_snapshots(
        previous,
        history,
        output,
        seed,
        known_exclusions,
        false,
        true,
    )
}

fn admit_with_lane_snapshots(
    previous: &Path,
    history: &Path,
    output: &Path,
    seed: u64,
    known_exclusions: bool,
    allow_immutable_lane_snapshots: bool,
    assessment: bool,
) -> Result<Value> {
    let (bytes, document) = read(history)?;
    let selected = json!({"policy":if known_exclusions {"known-exclusions"} else {"strict"},
        "historical_freshness":if known_exclusions {"unknown"} else {"operator-attested-complete"}});
    let recorded = document.get("seed_admission").cloned().unwrap_or_else(
        || json!({"policy":"strict","historical_freshness":"operator-attested-complete"}),
    );
    if document["kind"] != "mixed-care-seed-history"
        || document["schema"] != 1
        || (!known_exclusions && document["complete"] != true)
        || (known_exclusions && document["complete"] != false)
        || recorded != selected
    {
        return Err("strict admission requires complete attested seed history; incomplete history requires explicit known-exclusions".into());
    }
    if assessment
        && !document["assessment_seeds"]
            .as_array()
            .is_some_and(|seeds| seeds.iter().any(|value| value.as_u64() == Some(seed)))
    {
        return Err("care assessment requires an explicitly declared held-out seed".into());
    }
    let lane = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if known_exclusions || lane.join(".mixed-care-seed-reservations.json").exists() {
        mixed_lane_admission(history, lane, previous, &hash(&bytes), known_exclusions)?;
    }
    let source_name = source_name(previous)?;
    let (native_bytes, native) = read(&previous.join(source_name))?;
    let source_seed = native["seed"]
        .as_u64()
        .filter(|v| *v > 0)
        .ok_or("native source lacks seed provenance")?;
    if source_seed == seed {
        return Err("group seed reuses the native source seed".into());
    }
    let lineage = alife_training::native_receipt::Lineage::load(&native, previous)?;
    lineage.check_parent(&native_bytes)?;
    for frame in lineage.frames() {
        exclusions(&frame?, seed, assessment)?;
    }
    let consumed = document["consumed_seed_ranges"]
        .as_array()
        .ok_or("history lacks consumed seed ranges")?;
    if !consumed.iter().any(|pair| {
        pair.as_array().is_some_and(|v| {
            v.len() == 2
                && v[0].as_u64().is_some_and(|first| first <= source_seed)
                && v[1].as_u64().is_some_and(|last| last >= source_seed)
        })
    }) {
        return Err("consumed history must include the native source seed".into());
    }
    let mut source_hashes = serde_json::Map::new();
    for name in [
        source_name,
        "trained.alife-foundation",
        "actor-checkpoint.json",
        "value-checkpoint.json",
    ] {
        source_hashes.insert(
            name.into(),
            json!(hash(&std::fs::read(previous.join(name))?)),
        );
    }
    if document["source_sha256"] != Value::Object(source_hashes.clone()) {
        return Err("seed history is not bound to the exact native source receipts".into());
    }
    let mut seen = BTreeSet::new();
    let mut records = Vec::new();
    import(
        history,
        &hash(&bytes),
        seed,
        &mut seen,
        &mut records,
        0,
        &mut 0,
        assessment,
    )?;
    // Ordinary admission requires each actual ledger path as an exact-byte
    // import. Collect-only admission may retain an imported immutable snapshot,
    // but only when its verified raw digest matches the current ledger bytes.
    let mut lane_ledger_snapshots = Vec::new();
    {
        let lane = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if lane.exists() {
            for entry in std::fs::read_dir(lane)? {
                let entry = entry?;
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if entry.file_type()?.is_symlink() && name.starts_with('.') && name.contains("seed")
                {
                    return Err("seed reservation ledger must not be a symlink".into());
                }
                if name == ".grab-food-seed-reservations.json"
                    || name == ".mixed-care-seed-reservations.json"
                    || name.starts_with(".group50-seed-") && name.ends_with(".json")
                {
                    let ledger_path = entry.path().canonicalize()?;
                    if seen.contains(&ledger_path) {
                        continue;
                    }
                    if allow_immutable_lane_snapshots {
                        let (ledger_bytes, _) = read(&ledger_path)?;
                        let ledger_sha256 = hash(&ledger_bytes);
                        if let Some(record) = records.iter().find(|record| {
                            record["sha256"].as_str() == Some(ledger_sha256.as_str())
                        }) {
                            lane_ledger_snapshots.push(json!({
                                "ledger_path":ledger_path,
                                "snapshot_path":record["path"],
                                "sha256":ledger_sha256,
                            }));
                            continue;
                        }
                    }
                    return Err(format!(
                        "existing lane ledger requires an explicit exact-byte history import: {}",
                        entry.path().display()
                    )
                    .into());
                }
            }
        }
    }
    let mut provenance = json!({"schema":1,"world_seed":seed,"source_sha256":source_hashes,
        "seed_admission":selected,
        "historical_retry":false,"native_source_receipt":native,"evidence":records,"history_sha256":hash(&bytes)});
    if assessment {
        provenance["allocation"] = json!("declared-held-out-assessment");
        provenance["training_seed_reserved"] = json!(false);
    }
    if allow_immutable_lane_snapshots {
        // Reservation compares admission before and after taking the lane lock.
        // Filesystem enumeration order must not change the provenance value.
        lane_ledger_snapshots.sort_by(|left, right| {
            left["ledger_path"]
                .as_str()
                .cmp(&right["ledger_path"].as_str())
        });
        provenance["lane_ledger_snapshots"] = json!(lane_ledger_snapshots);
    }
    Ok(provenance)
}
