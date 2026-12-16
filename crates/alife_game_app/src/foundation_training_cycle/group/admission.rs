//! Read-only seed admission. A lack of historical evidence never becomes freshness.
use super::super::Result;
use alife_training::native_receipt::Lineage;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub(super) fn lane_dir(out: &Path) -> &Path {
    out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}
pub(super) fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub(super) fn read(path: &Path) -> Result<(Vec<u8>, Value)> {
    Ok(alife_training::native_receipt::read(path)?)
}
pub(super) fn source_name(prev: &Path) -> Result<&'static str> {
    let names: Vec<_> =
        ["cycle.json", "group50.json", "cpu-cycle.json"].into_iter().filter(|n| prev.join(n).is_file()).collect();
    match names.as_slice() {
        [n] => Ok(*n),
        [] => Err("source has no native training receipt".into()),
        _ => Err("source has ambiguous training receipt domains".into()),
    }
}
fn verified_source_links(prev: &Path) -> Result<Value> {
    let name = source_name(prev)?;
    if name == "cycle.json" {
        return Ok(Value::Null);
    }
    let lineage = Lineage::load(&read(&prev.join(name))?.1, prev)?;
    if let Some(err) = lineage.legacy_proof_error {
        return Err(err.into());
    }
    Ok(lineage.terminal_proof.unwrap_or(Value::Null))
}
fn mixed_lane_admission(hist: &Path, lane: &Path, prev: &Path, hsha: &str, known: bool) -> Result<()> {
    let root = Command::new("git").args(["rev-parse", "--show-toplevel"]).output()?;
    check!(root.status.success(), "mixed-lane admission requires the qualified source checkout");
    let root = PathBuf::from(std::str::from_utf8(&root.stdout)?.trim());
    check!(
        root.join("scripts/run_mixed_care_serial.py").is_file(),
        "mixed-lane admission requires the accepted recovery validator"
    );
    let links = match verified_source_links(prev) {
        Ok(link) => json!({"link": link, "error": null}),
        Err(e) => json!({"link": null, "error": e.to_string()}),
    };
    const PY: &str = r#"
import pathlib, sys, json, hashlib
sys.path.insert(0, str(pathlib.Path.cwd() / "scripts"))
import run_mixed_care_serial as mixed
doc, dig = mixed.load(pathlib.Path(sys.argv[1]))
mixed.require(dig == sys.argv[3], "group history changed during recovery validation")
ledger = pathlib.Path(sys.argv[2]) / mixed.LEDGER
if sys.argv[5] == "known-exclusions": mixed.recovery_attestation(doc, ledger)
runs = mixed.read_ledger(ledger)["runs"] if ledger.exists() else []
if sys.argv[5] == "known-exclusions": mixed.reconcile_prior_runs(doc, runs)
if runs:
    prior = runs[-1]
    mixed.require(not any(a["status"] == "pending" for a in prior["attempts"]), "prior mixed attempt is uncertain; reconcile it before group allocation")
    acc = [a for a in prior["attempts"] if a["status"] == "accepted"]
    latest = pathlib.Path(acc[-1]["directory"] if acc else prior["plan"]["source"]).resolve()
    exp = {n: (acc[-1]["sha256"] if acc else prior["plan"]["source_sha256"])[n] for n in mixed.FILES}
    ok = doc["source_sha256"] == exp and pathlib.Path(sys.argv[4]).samefile(latest)
    if not ok:
        exp_link = hashlib.sha256(json.dumps(exp, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        proof = json.loads(sys.argv[6])
        mixed.require(proof["error"] is None, proof["error"] or "invalid training ancestry")
        link = proof["link"] or {}
        lr, lh = mixed.inspector_io.load_json(latest / "cycle.json", mixed.seeds.MAX_DOCUMENT_BYTES)
        ok = link.get("pin_set_sha256") == exp_link and lh == exp["cycle.json"] and link.get("terminal_native_receipt") == lr
    mixed.require(ok, "group source does not descend from the latest surviving mixed checkpoint")
"#;
    let out = Command::new("python")
        .args(["-B", "-c", PY])
        .arg(hist.canonicalize()?)
        .arg(std::path::absolute(lane)?)
        .arg(hsha)
        .arg(prev.canonicalize()?)
        .arg(if known { "known-exclusions" } else { "strict" })
        .arg(serde_json::to_string(&links)?)
        .current_dir(root)
        .output()?;
    if !out.status.success() {
        return Err(
            format!("mixed-lane recovery/lineage admission failed: {}", String::from_utf8_lossy(&out.stderr)).into()
        );
    }
    Ok(())
}
#[cfg(feature = "cpu-training")]
pub(super) fn verify_recovery(prev: &Path, hist: &Path, lane: &Path) -> Result<()> {
    mixed_lane_admission(hist, lane, prev, &hash(&read(hist)?.0), true)
}
fn exclusions(value: &Value, seed: u64, assess: bool) -> Result<()> {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                if assess && k == "assessment_seed" {
                    v.as_u64().filter(|s| *s > 0).ok_or("assessment seed declaration must be a positive scalar")?;
                } else if k.ends_with("seed_ranges") || k.ends_with("seed_range") {
                    let vals = v.as_array().ok_or("invalid seed range evidence")?;
                    check!(vals.len() <= 100_000, "seed ranges exceed bounded entry count");
                    let items =
                        if vals.first().is_some_and(Value::is_u64) { std::slice::from_ref(v) } else { vals.as_slice() };
                    for pair in items {
                        let [a, b] = pair.as_array().ok_or("invalid excluded seed interval")?.as_slice() else {
                            return Err("invalid excluded seed interval".into());
                        };
                        let a = a.as_u64().filter(|x| *x > 0).ok_or("invalid excluded seed")?;
                        let b = b.as_u64().filter(|x| *x >= a).ok_or("invalid excluded seed")?;
                        check!(!(a..=b).contains(&seed), "group seed overlaps a known exclusion");
                    }
                } else if k == "assessment_seeds" {
                    for x in v.as_array().ok_or("invalid assessment seed evidence")? {
                        let d = x.as_u64().ok_or("invalid assessment seed")?;
                        check!(assess || d != seed, "group seed overlaps a known assessment");
                    }
                } else if matches!(k.as_str(), "seed" | "source_seed" | "world_seed" | "assessment_seed")
                    && v.as_u64() == Some(seed)
                {
                    return Err("group seed is a disclosed historical retry; new group admission rejects reuse".into());
                } else {
                    exclusions(v, seed, assess)?;
                }
            }
        }
        Value::Array(vals) => {
            for v in vals {
                exclusions(v, seed, assess)?;
            }
        }
        _ => {}
    }
    Ok(())
}
struct Importer {
    seed: u64,
    seen: BTreeSet<PathBuf>,
    records: Vec<Value>,
    bytes_total: u64,
    assess: bool,
}
impl Importer {
    fn import(&mut self, path: &Path, expected_sha: &str, depth: usize) -> Result<()> {
        check!(depth <= 8 && self.records.len() < 128, "seed evidence import budget exceeded");
        let path = path.canonicalize()?;
        check!(self.seen.insert(path.clone()), "duplicate/cyclic seed evidence import");
        let (bytes, doc) = read(&path)?;
        let sha = hash(&bytes);
        check!(sha == expected_sha, "seed evidence import changed");
        self.bytes_total =
            self.bytes_total.checked_add(bytes.len() as u64).ok_or("seed evidence byte count overflow")?;
        check!(self.bytes_total <= 64 * 1024 * 1024, "aggregate seed evidence exceeds64 MiB");
        check!(doc["schema"] == 1, "seed evidence requires schema 1");
        exclusions(&doc, self.seed, self.assess)?;
        if let Some(imports) = doc.get("imports") {
            for item in imports.as_array().ok_or("invalid seed evidence imports")? {
                let p = Path::new(item["path"].as_str().ok_or("missing seed import path")?);
                let child = if p.is_absolute() { p.to_owned() } else { path.parent().unwrap().join(p) };
                self.import(&child, item["sha256"].as_str().ok_or("missing seed import digest")?, depth + 1)?;
            }
        }
        self.records.push(json!({"path": path, "sha256": sha, "document": doc}));
        Ok(())
    }
}
pub(super) fn admit(prev: &Path, hist: &Path, out: &Path, seed: u64, known: bool) -> Result<Value> {
    admit_impl(prev, hist, out, seed, known, false, false)
}
#[cfg(feature = "cpu-training")]
pub(super) fn admit_collection(prev: &Path, hist: &Path, out: &Path, seed: u64, known: bool) -> Result<Value> {
    admit_impl(prev, hist, out, seed, known, true, false)
}
#[cfg(feature = "cpu-training")]
pub(super) fn admit_assessment(prev: &Path, hist: &Path, out: &Path, seed: u64, known: bool) -> Result<Value> {
    admit_impl(prev, hist, out, seed, known, false, true)
}
fn admit_impl(
    prev: &Path,
    hist: &Path,
    out: &Path,
    seed: u64,
    known: bool,
    allow_snap: bool,
    assess: bool,
) -> Result<Value> {
    let (bytes, doc) = read(hist)?;
    let hsha = hash(&bytes);
    let selected = json!({"policy": if known {"known-exclusions"} else {"strict"},
        "historical_freshness": if known {"unknown"} else {"operator-attested-complete"}});
    let recorded = doc
        .get("seed_admission")
        .cloned()
        .unwrap_or_else(|| json!({"policy": "strict", "historical_freshness": "operator-attested-complete"}));
    check!(
        doc["kind"] == "mixed-care-seed-history" && doc["schema"] == 1 && doc["complete"] == !known && recorded == selected,
        "strict admission requires complete attested seed history; incomplete history requires explicit known-exclusions"
    );
    check!(
        !assess || doc["assessment_seeds"].as_array().is_some_and(|s| s.iter().any(|v| v.as_u64() == Some(seed))),
        "care assessment requires an explicitly declared held-out seed"
    );
    let lane = lane_dir(out);
    if known || lane.join(".mixed-care-seed-reservations.json").exists() {
        mixed_lane_admission(hist, lane, prev, &hsha, known)?;
    }
    let name = source_name(prev)?;
    let (nbytes, native) = read(&prev.join(name))?;
    let src_seed = native["seed"].as_u64().filter(|v| *v > 0).ok_or("native source lacks seed provenance")?;
    check!(src_seed != seed, "group seed reuses the native source seed");
    let lineage = Lineage::load(&native, prev)?;
    lineage.check_parent(&nbytes)?;
    for frame in lineage.frames() {
        exclusions(&frame?, seed, assess)?;
    }
    let consumed = doc["consumed_seed_ranges"].as_array().ok_or("history lacks consumed seed ranges")?;
    let has_src = consumed.iter().any(|p| {
        p.as_array().is_some_and(|v| {
            v.len() == 2 && v[0].as_u64().is_some_and(|a| a <= src_seed) && v[1].as_u64().is_some_and(|b| b >= src_seed)
        })
    });
    check!(has_src, "consumed history must include the native source seed");
    let mut sh = serde_json::Map::new();
    for f in [name, "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"] {
        sh.insert(f.into(), json!(hash(&fs::read(prev.join(f))?)));
    }
    check!(
        doc["source_sha256"] == Value::Object(sh.clone()),
        "seed history is not bound to the exact native source receipts"
    );
    let mut imp = Importer { seed, seen: BTreeSet::new(), records: Vec::new(), bytes_total: 0, assess };
    imp.import(hist, &hsha, 0)?;
    let mut snaps = Vec::new();
    if lane.exists() {
        for entry in fs::read_dir(lane)? {
            let e = entry?;
            let n = e.file_name();
            let n = n.to_string_lossy();
            check!(
                !(e.file_type()?.is_symlink() && n.starts_with('.') && n.contains("seed")),
                "seed reservation ledger must not be a symlink"
            );
            if !(n == ".grab-food-seed-reservations.json"
                || n == ".mixed-care-seed-reservations.json"
                || (n.starts_with(".group50-seed-") && n.ends_with(".json")))
            {
                continue;
            }
            let ledger = e.path().canonicalize()?;
            if imp.seen.contains(&ledger) {
                continue;
            }
            if allow_snap {
                let sha = hash(&read(&ledger)?.0);
                if let Some(rec) = imp.records.iter().find(|r| r["sha256"].as_str() == Some(sha.as_str())) {
                    snaps.push(json!({"ledger_path": ledger, "snapshot_path": rec["path"], "sha256": sha}));
                    continue;
                }
            }
            return Err(format!(
                "existing lane ledger requires an explicit exact-byte history import: {}",
                e.path().display()
            )
            .into());
        }
    }
    let mut prov = json!({
        "schema":1,"world_seed":seed,"source_sha256":sh,"seed_admission":selected,
        "historical_retry":false,"native_source_receipt":native,"evidence":imp.records,"history_sha256":hsha
    });
    if assess {
        prov["allocation"] = json!("declared-held-out-assessment");
        prov["training_seed_reserved"] = json!(false);
    }
    if allow_snap {
        snaps.sort_by(|l, r| l["ledger_path"].as_str().cmp(&r["ledger_path"].as_str()));
        prov["lane_ledger_snapshots"] = json!(snaps);
    }
    Ok(prov)
}
