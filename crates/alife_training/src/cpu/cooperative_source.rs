//! Explicit founder-only continuation from a completed cooperative CPU round.
use super::{
    collector_output::{fingerprint, owned_root, publish_new, sync_directory_ancestry},
    read_cpu_cooperative_round, CpuCooperativeRoundResultV1, CPU_COOPERATIVE_ROUND_RESULT_FILE,
};
use crate::{
    native_receipt::{self, Lineage},
    resolve_isolated_training_output, FoundationTrainerCheckpoint, FoundationTrainingBackendV1,
    FoundationTrainingHandoffV1, PpoValueHeadCheckpoint,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Component, Path},
};

pub const CPU_COOPERATIVE_FOUNDER_MODE: &str = "native_cpu_cooperative_founder";
const RECEIPT: &str = "cpu-cycle.json";
const HANDOFF: &str = "training-handoff.json";
const SOURCE_HANDOFF: &str = "cooperative-source-handoff.json";
const ROUND: &str = "cooperative-result/cooperative-round.json";
const STAGING: &str = ".cooperative-source-staging";
const PHASE: &[u8] = b"complete-fresh-cohort-cpu";
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_STAGES: usize = 256;
const STANDARD: [&str; 6] =
    [RECEIPT, HANDOFF, "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json", "phase.txt"];
const OUTPUT_PINS: [&str; 4] = [HANDOFF, "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"];
type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub struct CpuNativeFounderSource {
    pub receipt: Value,
    pub handoff: FoundationTrainingHandoffV1,
    pub files: BTreeMap<String, Vec<u8>>,
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn hash(bytes: &[u8]) -> String {
    native_receipt::sha256(bytes)
}
fn exact(a: &impl serde::Serialize, b: &impl serde::Serialize) -> Result<bool> {
    Ok(serde_json::to_vec(a)? == serde_json::to_vec(b)?)
}

fn relative(key: &str) -> Result<()> {
    if key.is_empty()
        || key.contains(['\\', ':'])
        || !Path::new(key).components().all(|p| matches!(p, Component::Normal(_)))
        || key.split('/').any(|p| matches!(p, "" | "." | ".."))
    {
        return Err(invalid("native founder artifact path is not canonical and relative").into());
    }
    Ok(())
}

fn read_file(root: &Path, key: &str) -> Result<Vec<u8>> {
    relative(key)?;
    let mut path = root.to_path_buf();
    for part in Path::new(key).components() {
        path.push(part.as_os_str());
        if fs::symlink_metadata(&path)?.file_type().is_symlink() {
            return Err(invalid("native founder artifacts must not contain symlinks").into());
        }
    }
    let meta = fs::symlink_metadata(&path)?;
    if !meta.is_file() || meta.len() > MAX_FILE_BYTES || !path.canonicalize()?.starts_with(root) {
        return Err(invalid("invalid native founder artifact or byte limit").into());
    }
    let bytes = fs::read(&path)?;
    if bytes.len() as u64 != meta.len() {
        return Err(invalid("native founder artifact changed while reading").into());
    }
    Ok(bytes)
}

fn asset_digest(handoff: &FoundationTrainingHandoffV1) -> Result<String> {
    let asset = handoff
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or_else(|| invalid("native founder handoff lacks candidate asset"))?;
    Ok(asset.digest().bytes().iter().map(|b| format!("{b:02x}")).collect())
}

fn validate_header(receipt: &Value, handoff: &FoundationTrainingHandoffV1) -> Result<()> {
    if receipt["schema_version"] != 1
        || receipt["complete"] != true
        || receipt["backend"] != "native-cpu"
        || !matches!(
            receipt["mode"].as_str(),
            Some("native_cpu_fresh_cohort" | CPU_COOPERATIVE_FOUNDER_MODE | super::CPU_UNTRAINED_FOUNDER_MODE)
        )
        || receipt["receipt_filename"] != RECEIPT
        || receipt["handoff_filename"] != HANDOFF
        || receipt["biological_objective_version"] != 2
        || receipt["critic_objective_version"] != 1
        || receipt["objective_state_reset"] != false
        || receipt["policy_version"] != handoff.policy_version
        || receipt["actor_optimizer_step"] != handoff.actor.optimizer_step
        || receipt["value_optimizer_step"] != handoff.value.optimizer_step
        || receipt["seed"].as_u64().is_none_or(|s| s == 0)
        || receipt["founder_seed_base"].as_u64().is_none_or(|s| s == 0)
        || match receipt.get("fixture") {
            Some(v) => !v.is_boolean(),
            None => receipt["mode"] == CPU_COOPERATIVE_FOUNDER_MODE,
        }
        || receipt["new_asset_digest"] != asset_digest(handoff)?
        || handoff.origin != FoundationTrainingBackendV1::NativeCpu
    {
        return Err(invalid("native CPU founder receipt identity or optimizer ages disagree").into());
    }
    Ok(())
}

pub fn read_cpu_founder_source(directory: &Path) -> Result<CpuNativeFounderSource> {
    let root = owned_root(directory)?;
    for name in ["cycle.json", "group50.json", "collector-commit.json"] {
        match fs::symlink_metadata(root.join(name)) {
            Ok(_) => return Err(invalid("native CPU founder has mixed receipt domains").into()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    let mut files: BTreeMap<String, Vec<u8>> =
        STANDARD.into_iter().map(|n| Ok((n.into(), read_file(&root, n)?))).collect::<Result<_>>()?;
    if std::str::from_utf8(&files["phase.txt"])?.trim() != std::str::from_utf8(PHASE)? {
        return Err(invalid("native CPU founder lacks its completed phase marker").into());
    }
    let receipt = native_receipt::parse(&files[RECEIPT])?;
    match fs::symlink_metadata(root.join("compiler-inputs.json")) {
        Ok(_) => {
            files.insert("compiler-inputs.json".into(), read_file(&root, "compiler-inputs.json")?);
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound && receipt["mode"] != CPU_COOPERATIVE_FOUNDER_MODE => {}
        Err(e) => return Err(e.into()),
    }
    let handoff: FoundationTrainingHandoffV1 = serde_json::from_slice(&files[HANDOFF])?;
    handoff.validate()?;
    validate_header(&receipt, &handoff)?;
    if receipt["mode"] == super::CPU_UNTRAINED_FOUNDER_MODE {
        super::fresh_founder::validate_source(&receipt, &handoff)?;
        let names: BTreeSet<_> = fs::read_dir(&root)?
            .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
            .collect::<io::Result<_>>()?;
        if names != STANDARD.into_iter().map(str::to_owned).collect() {
            return Err(invalid("untrained founder requires exactly its six standard source files").into());
        }
    }
    let actor: FoundationTrainerCheckpoint = serde_json::from_slice(&files["actor-checkpoint.json"])?;
    let value: PpoValueHeadCheckpoint = serde_json::from_slice(&files["value-checkpoint.json"])?;
    let inputs = files
        .get("compiler-inputs.json")
        .map(|b| serde_json::from_slice::<alife_core::PhenotypeCompilerInputs>(b))
        .transpose()?;
    let inputs_match = inputs.map_or(Ok(true), |i| exact(&i, &handoff.compiler_inputs))?;
    if !exact(&actor, &handoff.actor)?
        || !exact(&value, &handoff.value)?
        || !inputs_match
        || handoff
            .compiler_inputs
            .n2048_candidate_asset()
            .ok_or_else(|| invalid("native source lacks candidate asset"))?
            .encode_canonical()?
            != files["trained.alife-foundation"]
        || OUTPUT_PINS.iter().any(|n| receipt["native_output_sha256"][*n] != hash(&files[*n]))
    {
        return Err(invalid("native CPU founder differs from its exact typed handoff or native pins").into());
    }
    let lineage = Lineage::load(&receipt, &root)?;
    lineage.verify_at(&root)?;
    lineage.check_parent(&files[RECEIPT])?;
    if receipt["mode"] == CPU_COOPERATIVE_FOUNDER_MODE {
        for n in [SOURCE_HANDOFF, ROUND] {
            files.insert(n.into(), read_file(&root, n)?);
        }
        validate_cooperative(&root, &receipt, &handoff, &files)?;
    }
    Ok(CpuNativeFounderSource { receipt, handoff, files })
}

fn consumed_ranges(result: &CpuCooperativeRoundResultV1) -> Value {
    let seeds: BTreeSet<_> = result.plan.members.iter().map(|m| m.assignment.world_seed).collect();
    json!(seeds.into_iter().map(|s| [s, s]).collect::<Vec<_>>())
}

fn validate_cooperative(
    root: &Path,
    receipt: &Value,
    handoff: &FoundationTrainingHandoffV1,
    files: &BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let result = read_cpu_cooperative_round(&root.join("cooperative-result"))?;
    let prior: FoundationTrainingHandoffV1 = serde_json::from_slice(&files[SOURCE_HANDOFF])?;
    prior.validate()?;
    let parent_hash = receipt["seed_provenance"]["native_source_receipt_ref"]
        .as_str()
        .ok_or_else(|| invalid("cooperative founder lacks its archived predecessor reference"))?;
    let parent_bytes = native_receipt::read_ancestry_blob(root, parent_hash)?;
    let parent = native_receipt::parse(&parent_bytes)?;
    validate_header(&parent, &prior)?;
    let parent_lineage = Lineage::load(&parent, root)?;
    let parent_pins = json!({
        RECEIPT: hash(&parent_bytes),
        "trained.alife-foundation": parent["native_output_sha256"]["trained.alife-foundation"],
        "actor-checkpoint.json": parent["native_output_sha256"]["actor-checkpoint.json"],
        "value-checkpoint.json": parent["native_output_sha256"]["value-checkpoint.json"],
    });
    let expected_outputs: serde_json::Map<_, _> = [
        HANDOFF,
        "trained.alife-foundation",
        "actor-checkpoint.json",
        "value-checkpoint.json",
        "compiler-inputs.json",
        SOURCE_HANDOFF,
        ROUND,
    ]
    .into_iter()
    .map(|n| (n.to_owned(), json!(hash(&files[n]))))
    .collect();
    if Sha256::digest(&files[SOURCE_HANDOFF])[..] != result.plan.source_handoff_sha256
        || parent["native_output_sha256"][HANDOFF] != hash(&files[SOURCE_HANDOFF])
        || !exact(&prior, &result.source_handoff)?
        || !exact(handoff, &result.output_handoff)?
        || receipt["native_output_sha256"] != Value::Object(expected_outputs)
        || receipt["cooperative_result_sha256"] != hash(&files[ROUND])
        || receipt["cooperative_result_payload_sha256"] != json!(result.payload_sha256)
        || receipt["cooperative_plan_sha256"] != json!(result.plan.payload_sha256)
        || receipt["consumed_seed_ranges"] != consumed_ranges(&result)
        || receipt["seed"] != parent["seed"]
        || receipt["founder_seed_base"] != parent["founder_seed_base"]
        || receipt["source_policy_version"] != prior.policy_version
        || receipt["collection_policy_version"] != result.plan.snapshot.policy_version
        || receipt["initial_actor_optimizer_step"] != prior.actor.optimizer_step
        || receipt["initial_value_optimizer_step"] != prior.value.optimizer_step
        || receipt["actor_optimizer_updates"].as_u64()
            != handoff.actor.optimizer_step.checked_sub(prior.actor.optimizer_step).map(u64::from)
        || receipt["value_optimizer_updates"].as_u64()
            != handoff.value.optimizer_step.checked_sub(prior.value.optimizer_step).map(u64::from)
        || receipt["seed_provenance"]["source_sha256"] != parent_pins
        || receipt["fixture"] != parent_lineage.contains_fixture()?
        || receipt["continuation_kind"] != "fresh-lives-only-cooperative-founder"
        || receipt["member_historical_freshness"] != "unasserted"
        || receipt["seed_admission"]
            != json!({"policy":"explicit-cooperative-members","historical_freshness":"unasserted"})
        || receipt["seed_provenance"]["seed_admission"] != receipt["seed_admission"]
        || receipt["private_lifetime_continuation"] != "none; fresh lives only"
        || receipt["candidate_acceptance"] != "none; explicit source materialization only"
    {
        return Err(invalid("cooperative founder proof, consumed seeds or inherited source identity disagree").into());
    }
    Ok(())
}

pub fn materialize_cpu_cooperative_source(
    source_native: &Path,
    result_directory: &Path,
    new_output: &Path,
) -> Result<Value> {
    if fs::symlink_metadata(new_output).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(invalid("cooperative source output must not be a symlink").into());
    }
    let (source_root, round_root) = (owned_root(source_native)?, owned_root(result_directory)?);
    let output = resolve_isolated_training_output(new_output, [&source_root, &round_root].map(|p| p.as_path()))?;
    let source = read_cpu_founder_source(&source_root)?;
    let result = read_cpu_cooperative_round(&round_root)?;
    let result_bytes = read_file(&round_root, CPU_COOPERATIVE_ROUND_RESULT_FILE)?;
    let pinned: CpuCooperativeRoundResultV1 = serde_json::from_slice(&result_bytes)?;
    pinned.validate()?;
    if !exact(&pinned, &result)?
        || Sha256::digest(&source.files[HANDOFF])[..] != result.plan.source_handoff_sha256
        || !exact(&source.handoff, &result.source_handoff)?
    {
        return Err(invalid("cooperative round does not bind the selected native source handoff").into());
    }
    let mut lineage = Lineage::load(&source.receipt, &source_root)?;
    let fixture = lineage.contains_fixture()?;
    let parent_hash = lineage.retain_parent(source.files[RECEIPT].clone())?;
    let handoff = &result.output_handoff;
    let asset =
        handoff.compiler_inputs.n2048_candidate_asset().ok_or_else(|| invalid("round output lacks candidate asset"))?;
    let mut expected: BTreeMap<String, Vec<u8>> = BTreeMap::from([
        (HANDOFF.into(), serde_json::to_vec(handoff)?),
        ("trained.alife-foundation".into(), asset.encode_canonical()?),
        ("actor-checkpoint.json".into(), serde_json::to_vec(&handoff.actor)?),
        ("value-checkpoint.json".into(), serde_json::to_vec(&handoff.value)?),
        ("compiler-inputs.json".into(), serde_json::to_vec(&handoff.compiler_inputs)?),
        ("phase.txt".into(), PHASE.to_vec()),
        (SOURCE_HANDOFF.into(), source.files[HANDOFF].clone()),
        (ROUND.into(), result_bytes),
    ]);
    let native_output: BTreeMap<_, _> =
        expected.iter().filter(|(n, _)| n.as_str() != "phase.txt").map(|(n, b)| (n.clone(), hash(b))).collect();
    let source_pins: BTreeMap<_, _> =
        [RECEIPT, "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"]
            .into_iter()
            .map(|n| (n.to_owned(), hash(&source.files[n])))
            .collect();
    let seed_admission = json!({"policy":"explicit-cooperative-members","historical_freshness":"unasserted"});
    let receipt = json!({
        "schema_version":1,"complete":true,"mode":CPU_COOPERATIVE_FOUNDER_MODE,
        "receipt_filename":RECEIPT,"handoff_filename":HANDOFF,"backend":"native-cpu",
        "continuation_kind":"fresh-lives-only-cooperative-founder","fixture":fixture,
        "biological_objective_version":2,"critic_objective_version":1,"objective_state_reset":false,
        "source_policy_version":source.handoff.policy_version,"policy_version":handoff.policy_version,
        "collection_policy_version":result.plan.snapshot.policy_version,
        "seed":source.receipt["seed"],"founder_seed_base":source.receipt["founder_seed_base"],
        "initial_actor_optimizer_step":source.handoff.actor.optimizer_step,
        "initial_value_optimizer_step":source.handoff.value.optimizer_step,
        "actor_optimizer_step":handoff.actor.optimizer_step,"value_optimizer_step":handoff.value.optimizer_step,
        "actor_optimizer_updates":handoff.actor.optimizer_step.checked_sub(source.handoff.actor.optimizer_step),
        "value_optimizer_updates":handoff.value.optimizer_step.checked_sub(source.handoff.value.optimizer_step),
        "new_asset_digest":asset_digest(handoff)?,"native_output_sha256":native_output,
        "cooperative_result_sha256":hash(&expected[ROUND]),"cooperative_result_payload_sha256":result.payload_sha256,
        "cooperative_plan_sha256":result.plan.payload_sha256,"consumed_seed_ranges":consumed_ranges(&result),
        "member_historical_freshness":"unasserted","seed_admission":seed_admission,
        "seed_provenance":{"source_sha256":source_pins,"native_source_receipt_ref":parent_hash,"seed_admission":seed_admission},
        "private_lifetime_continuation":"none; fresh lives only","candidate_acceptance":"none; explicit source materialization only"
    });
    expected.insert(RECEIPT.into(), serde_json::to_vec(&receipt)?);
    expected.extend(lineage.raw_files()?);
    publish_files(&output, &expected)?;
    let admitted = read_cpu_founder_source(&output)?;
    if !exact(&admitted.handoff, handoff)? || admitted.receipt != receipt {
        return Err(invalid("materialized cooperative founder changed during publication").into());
    }
    Ok(admitted.receipt)
}

fn stage_prefix(key: &str, bytes: &[u8]) -> String {
    let mut d = Sha256::new();
    d.update(b"ALIFE-COOPERATIVE-SOURCE-STAGE-V1");
    d.update((key.len() as u64).to_le_bytes());
    d.update(key.as_bytes());
    d.update(bytes);
    format!("{:x}-", d.finalize())
}

fn verify_tree(root: &Path, expected: &BTreeMap<String, Vec<u8>>) -> Result<()> {
    let stages: BTreeMap<_, _> = expected.iter().map(|(k, b)| (stage_prefix(k, b), b)).collect();
    let mut dirs = BTreeSet::from([STAGING.to_owned()]);
    for key in expected.keys() {
        relative(key)?;
        let mut p = Path::new(key).parent();
        while let Some(path) = p.filter(|p| !p.as_os_str().is_empty()) {
            dirs.insert(path.to_str().ok_or_else(|| invalid("non-UTF8 founder directory"))?.replace('\\', "/"));
            p = path.parent();
        }
    }
    fn visit(
        root: &Path,
        dir: &Path,
        exp: &BTreeMap<String, Vec<u8>>,
        dirs: &BTreeSet<String>,
        stages: &BTreeMap<String, &Vec<u8>>,
        depth: usize,
    ) -> Result<()> {
        if depth > 4 {
            return Err(invalid("cooperative source directory depth exceeded").into());
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let key = path
                .strip_prefix(root)?
                .to_str()
                .ok_or_else(|| invalid("non-UTF8 founder artifact"))?
                .replace('\\', "/");
            let kind = entry.file_type()?;
            if kind.is_symlink() || !path.canonicalize()?.starts_with(root) {
                return Err(invalid("cooperative source artifact escapes its owned directory").into());
            }
            if kind.is_dir() {
                if !dirs.contains(&key) {
                    return Err(invalid("foreign cooperative source directory").into());
                }
                visit(root, &path, exp, dirs, stages, depth + 1)?;
            } else if kind.is_file() {
                if let Some(bytes) = exp.get(&key) {
                    if read_file(root, &key)? != *bytes {
                        return Err(invalid("existing cooperative source bytes disagree").into());
                    }
                } else if let Some(name) = key.strip_prefix(&format!("{STAGING}/")) {
                    let (prefix, exp_b) = stages
                        .iter()
                        .find(|(p, _)| name.starts_with(p.as_str()))
                        .ok_or_else(|| invalid("foreign cooperative source stage"))?;
                    let num = name
                        .strip_prefix(prefix.as_str())
                        .and_then(|s| s.strip_suffix(".pending"))
                        .ok_or_else(|| invalid("invalid cooperative source stage suffix"))?;
                    let idx = num.parse::<usize>()?;
                    if idx >= MAX_STAGES
                        || num != idx.to_string()
                        || fs::metadata(&path)?.len() > exp_b.len() as u64
                        || !exp_b.starts_with(&read_file(root, &key)?)
                    {
                        return Err(invalid("cooperative source stage bytes disagree").into());
                    }
                } else {
                    return Err(invalid("foreign cooperative source file").into());
                }
            } else {
                return Err(invalid("nonregular cooperative source artifact").into());
            }
        }
        Ok(())
    }
    visit(root, root, expected, &dirs, &stages, 0)
}

fn publish_files(output: &Path, expected: &BTreeMap<String, Vec<u8>>) -> Result<()> {
    match fs::symlink_metadata(output) {
        Ok(_) => (),
        Err(e) if e.kind() == io::ErrorKind::NotFound => fs::create_dir_all(output)?,
        Err(e) => return Err(e.into()),
    }
    let root = owned_root(output)?;
    verify_tree(&root, expected)?;
    fs::create_dir_all(root.join(STAGING))?;
    for key in
        expected.keys().filter(|n| n.as_str() != RECEIPT).chain(expected.keys().filter(|n| n.as_str() == RECEIPT))
    {
        let (bytes, target) = (&expected[key], root.join(key));
        if target.exists() {
            fingerprint(&target, true)?;
            continue;
        }
        let parent = target.parent().ok_or_else(|| invalid("founder file lacks parent"))?;
        fs::create_dir_all(parent)?;
        let prefix = stage_prefix(key, bytes);
        let mut selected = None;
        for idx in 0..MAX_STAGES {
            let pending = root.join(STAGING).join(format!("{prefix}{idx}.pending"));
            if pending.exists() {
                if fs::metadata(&pending)?.len() == bytes.len() as u64 {
                    fingerprint(&pending, true)?;
                    selected = Some(pending);
                    break;
                }
                continue;
            }
            let mut file = OpenOptions::new().write(true).create_new(true).open(&pending)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            selected = Some(pending);
            break;
        }
        let pending = selected.ok_or_else(|| invalid("cooperative source stage capacity exhausted"))?;
        sync_directory_ancestry(parent)?;
        publish_new(&pending, &target)?;
    }
    sync_directory_ancestry(&root.join(STAGING))?;
    verify_tree(&root, expected)
}
