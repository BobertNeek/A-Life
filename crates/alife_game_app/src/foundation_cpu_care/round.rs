//! Serial care collection from one frozen source, followed by one existing
//! cooperative learner. This is a dispatch parity control, not serial learning.
use super::*;
use crate::foundation_training_cycle::{
    admit_native_cpu_care_seed, read_native_cpu_care_evidence, verify_native_cpu_care_recovery,
};
use alife_training::{resolve_isolated_training_output, FoundationTrainingBackendV1, FoundationTrainingHandoffV1};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs::OpenOptions};

const PLAN_FILE: &str = "care-round-plan.json";
const OWNER_FILE: &str = ".care-round-owner.lock";
const ADMISSION_HELPERS: [&str; 5] = [
    "run_mixed_care_serial.py",
    "grab_food_seed_reservations.py",
    "mixed_care_ledger.py",
    "care_host.py",
    "summarize_ppo_diagnostics.py",
];
const SOURCE_FILES: &str =
    "cpu-cycle.json trained.alife-foundation actor-checkpoint.json value-checkpoint.json training-handoff.json phase.txt";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuCareRoundPriorV1 {
    DeterministicV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCareRoundLessonV1 {
    pub collector_run_id: String,
    pub seed: u64,
    pub lesson: FoundationTeacherLesson,
    pub decisions: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCareRoundSpecV1 {
    pub schema_version: u16,
    pub previous: PathBuf,
    pub seed_history: PathBuf,
    pub output: PathBuf,
    #[serde(default)]
    pub known_exclusions: bool,
    pub temperature: f32,
    pub prior: CpuCareRoundPriorV1,
    pub window_ticks: usize,
    pub burn_in: usize,
    pub effective_batch_size: usize,
    #[serde(default)]
    pub record_diagnostic_replay: bool,
    pub collectors: Vec<CpuCareRoundLessonV1>,
}

/// Immutable recipe approved before any reservation. The coordinator's existing
/// V1 plan is subsequently sealed from these assignments and their actual commits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCareRoundPlanV1 {
    pub schema_version: u16,
    pub kind: String,
    pub spec: CpuCareRoundSpecV1,
    pub source_sha256: BTreeMap<String, String>,
    pub seed_evidence_sha256: BTreeMap<PathBuf, String>,
    pub executable_sha256: String,
    pub admission_checkout: Option<PathBuf>,
    pub admission_helpers_sha256: BTreeMap<PathBuf, String>,
    pub prior_provider_identity: String,
    pub snapshot: CpuCollectionSnapshotV1,
    pub assignments: Vec<CpuCollectorAssignmentV1>,
    pub payload_sha256: [u8; 32],
}

fn qualified_checkout() -> Result<PathBuf> {
    let out = std::process::Command::new("git").args(["rev-parse", "--show-toplevel"]).output()?;
    ok(out.status.success(), "requires qualified checkout")?;
    Ok(PathBuf::from(std::str::from_utf8(&out.stdout)?.trim()).canonicalize()?)
}
fn producer_id() -> Result<(String, String)> {
    let exe = file_sha(&std::env::current_exe()?.canonicalize()?)?;
    let prov = RuntimeSemanticPrior::deterministic_for_training(0).metrics.provider_identity;
    Ok((exe, prov))
}
fn source_sha_map(prev: &Path) -> Result<BTreeMap<String, String>> {
    Ok(read_cpu_founder_source(prev)?.files.into_iter().map(|(n, b)| (n, sha(&b))).collect())
}
fn helper_hashes(co: &Path) -> Result<BTreeMap<PathBuf, String>> {
    ADMISSION_HELPERS
        .into_iter()
        .map(|n| {
            let p = co.join("scripts").join(n);
            Ok((p.clone(), file_sha(&p)?))
        })
        .collect()
}
fn check_isolated(out: &Path, prev: &Path, ev: &BTreeMap<PathBuf, String>) -> Result<()> {
    let keep = ev.keys().map(PathBuf::as_path).chain(std::iter::once(prev));
    ok(resolve_isolated_training_output(out, keep)? == out, "round output changed")
}
fn ev_entry(r: &Value) -> Result<(PathBuf, &str)> {
    Ok((PathBuf::from(j_str(r, "path")?), j_str(r, "sha256")?))
}
fn portable_run_id(name: &str) -> bool {
    let lo = name.to_ascii_lowercase();
    !name.is_empty()
        && name.len() <= 64
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && !matches!(lo.as_str(), "con" | "prn" | "aux" | "nul")
        && !(lo.len() == 4
            && (lo.starts_with("com") || lo.starts_with("lpt"))
            && matches!(lo.as_bytes()[3], b'1'..=b'9'))
}
fn check_spec(spec: &CpuCareRoundSpecV1) -> Result<()> {
    let (mut seeds, mut ids) = (BTreeSet::new(), BTreeSet::new());
    let span = spec.window_ticks.checked_add(spec.burn_in);
    let valid = spec.schema_version == 1
        && (1..=16).contains(&spec.collectors.len())
        && spec.window_ticks != 0
        && spec.effective_batch_size != 0
        && span.is_some_and(|n| n <= alife_training::MAX_TRAINING_SEQUENCE_TICKS);
    ok(valid, "care round requires schema1 and valid replay bounds")?;
    ppo_cfg(spec.temperature).validate()?;
    for l in &spec.collectors {
        let item_ok = portable_run_id(&l.collector_run_id)
            && ids.insert(l.collector_run_id.to_ascii_lowercase())
            && l.seed != 0
            && seeds.insert(l.seed)
            && (1..=128).contains(&l.decisions)
            && is_care_lesson(l.lesson);
        ok(item_ok, "requires unique IDs/seeds and valid lesson doses")?;
    }
    let sorted = spec.collectors.windows(2).all(|w| w[0].collector_run_id < w[1].collector_run_id);
    ok(sorted, "care round dispatch order must be canonical")
}
fn assignments(
    spec: &CpuCareRoundSpecV1,
    src: &BTreeMap<String, String>,
    exe: &str,
    prov: &str,
) -> Result<Vec<CpuCollectorAssignmentV1>> {
    spec.collectors
        .iter()
        .map(|l| {
            let lv = serde_json::to_value(l.lesson)?;
            let lesson = lv.as_str().ok_or("invalid lesson")?.into();
            let tup = (l, spec.temperature, spec.prior, spec.record_diagnostic_replay, src, exe, prov);
            Ok(CpuCollectorAssignmentV1 {
                collector_run_id: l.collector_run_id.clone(),
                backend: FoundationTrainingBackendV1::NativeCpu,
                producer_revision: format!("binary-sha256:{exe}"),
                world_seed: l.seed,
                sampling_seed: l.seed as u32 ^ (l.seed >> 32) as u32,
                sampling_counter_start: 0,
                sampling_counter_end: u32::try_from(l.decisions + 1)?,
                lesson,
                episode_config_sha256: sha_json(b"ALIFE-SERIAL-CPU-CARE-EPISODE-V1", &tup)?,
            })
        })
        .collect()
}

impl CpuCareRoundPlanV1 {
    fn digest(&self) -> Result<[u8; 32]> {
        let body = (
            self.schema_version,
            &self.kind,
            &self.spec,
            &self.source_sha256,
            &self.seed_evidence_sha256,
            &self.executable_sha256,
            &self.admission_checkout,
            &self.admission_helpers_sha256,
            &self.prior_provider_identity,
            &self.snapshot,
            &self.assignments,
        );
        sha_json(b"ALIFE-SERIAL-CPU-CARE-PLAN-V1", &body)
    }
    fn validate(&self) -> Result<()> {
        check_spec(&self.spec)?;
        let base: Vec<_> = SOURCE_FILES.split(' ').collect();
        let extra = "compiler-inputs.json cooperative-source-handoff.json cooperative-result/cooperative-round.json";
        let helpers_ok = if self.spec.known_exclusions {
            self.admission_helpers_sha256.len() == ADMISSION_HELPERS.len()
        } else {
            self.admission_helpers_sha256.is_empty()
        };
        let exp = assignments(&self.spec, &self.source_sha256, &self.executable_sha256, &self.prior_provider_identity)?;
        let valid = self.schema_version == 1
            && self.kind == "serial-cpu-care-round"
            && self.payload_sha256 == self.digest()?
            && (base.len()..=base.len() + 3).contains(&self.source_sha256.len())
            && self.source_sha256.keys().all(|n| base.contains(&n.as_str()) || extra.split(' ').any(|e| e == n))
            && base.iter().all(|n| self.source_sha256.contains_key(*n))
            && self.seed_evidence_sha256.contains_key(&self.spec.seed_history)
            && self.seed_evidence_sha256.len() <= 128
            && self.spec.previous.is_absolute()
            && self.spec.seed_history.is_absolute()
            && self.spec.output.is_absolute()
            && hex64(&self.executable_sha256)
            && hex64(&self.prior_provider_identity)
            && self.spec.known_exclusions == self.admission_checkout.is_some()
            && helpers_ok
            && self.source_sha256.values().chain(self.seed_evidence_sha256.values()).all(|s| hex64(s))
            && self.assignments == exp;
        ok(valid, "care round plan seal/assignment inventory invalid")
    }
    fn verify_inputs(&self) -> Result<FoundationTrainingHandoffV1> {
        self.validate()?;
        if let Some(co) = &self.admission_checkout {
            ok(qualified_checkout()? == *co, "admission checkout changed")?;
            let same_h = helper_hashes(co)? == self.admission_helpers_sha256;
            ok(same_h, "admission helper bytes changed")?;
        }
        let (exe, prov) = producer_id()?;
        let same_p = exe == self.executable_sha256 && prov == self.prior_provider_identity;
        ok(same_p, "executable/prior identity changed")?;
        check_hashes(Some(&self.spec.previous), &self.source_sha256, "source changed")?;
        check_hashes(None, &self.seed_evidence_sha256, "seed evidence changed")?;
        if self.spec.known_exclusions {
            let lane = self.spec.output.join("collectors");
            verify_native_cpu_care_recovery(&self.spec.previous, &self.spec.seed_history, &lane)?;
        }
        let same_inv = self.source_sha256 == source_sha_map(&self.spec.previous)?;
        ok(same_inv, "native source artifact inventory changed")?;
        let handoff = source_handoff(&self.spec.previous)?;
        let same_snap = capture(&handoff, &self.spec)? == self.snapshot;
        ok(same_snap, "care round source snapshot changed")?;
        Ok(handoff)
    }
}

fn source_handoff(previous: &Path) -> Result<FoundationTrainingHandoffV1> {
    let v = crate::validate_foundation_training_group_source(previous)?;
    let native = v["source_receipt_filename"] == "cpu-cycle.json" && v["source_execution_domain"] == "native-cpu";
    ok(native, "care round V1 requires native CPU source")?;
    let (bytes, _) = read_native_cpu_care_evidence(&previous.join("training-handoff.json"))?;
    let handoff: FoundationTrainingHandoffV1 = serde_json::from_slice(&bytes)?;
    let is_cpu = handoff.origin == FoundationTrainingBackendV1::NativeCpu;
    ok(is_cpu, "source must retain native CPU history")?;
    Ok(handoff)
}
fn capture(src: &FoundationTrainingHandoffV1, spec: &CpuCareRoundSpecV1) -> Result<CpuCollectionSnapshotV1> {
    let adm = src.clone().admit()?;
    let trainer = CpuFoundationTrainer::from_checkpoint(adm.phenotype, adm.foundation, adm.actor)?;
    let grounded = trainer.phenotype().sensor_profile() == SensorProfile::GroundedTerrainVisionV1;
    ok(grounded, "care round requires grounded natural-senses")?;
    let value = CpuValueHead::from_checkpoint(adm.value)?;
    let next = src.policy_version.checked_add(1).ok_or("policy version overflow")?;
    let cfg = ppo_cfg(spec.temperature);
    Ok(CpuCollectionSnapshotV1::capture(&trainer, &value, &src.compiler_inputs, cfg, next)?)
}
fn check_history_depth(records: &[Value], path: &Path, depth: usize) -> Result<()> {
    ok(depth <= 7, "history must leave one import level")?;
    let rec = records
        .iter()
        .find(|r| r["path"].as_str().is_some_and(|p| Path::new(p) == path))
        .ok_or("admitted history record missing")?;
    if let Some(imports) = rec["document"].get("imports") {
        for imp in imports.as_array().ok_or("history imports invalid")? {
            let child = Path::new(j_str(imp, "path")?);
            let child = if child.is_absolute() {
                child.to_owned()
            } else {
                path.parent().ok_or("history lacks parent")?.join(child)
            };
            check_history_depth(records, &child.canonicalize()?, depth + 1)?;
        }
    }
    Ok(())
}

/// Prepare without dispatch, reservation, environment changes or source mutation.
pub fn prepare_cpu_care_round(mut spec: CpuCareRoundSpecV1) -> Result<CpuCareRoundPlanV1> {
    spec.collectors.sort_by(|a, b| a.collector_run_id.cmp(&b.collector_run_id));
    check_spec(&spec)?;
    spec.previous = spec.previous.canonicalize()?;
    spec.seed_history = spec.seed_history.canonicalize()?;
    let keep = [&spec.previous, &spec.seed_history].map(PathBuf::as_path);
    spec.output = resolve_isolated_training_output(&spec.output, keep)?;
    ok(!spec.output.exists(), "prepare requires new output dir")?;
    let handoff = source_handoff(&spec.previous)?;
    let admission_checkout = if spec.known_exclusions { Some(qualified_checkout()?) } else { None };
    let admission_helpers_sha256 = match &admission_checkout {
        Some(co) => helper_hashes(co)?,
        None => BTreeMap::new(),
    };
    let source_sha256 = source_sha_map(&spec.previous)?;
    let mut evidence = BTreeMap::new();
    for l in &spec.collectors {
        let out = spec.output.join("collectors").join(&l.collector_run_id);
        let prov = admit_native_cpu_care_seed(&spec.previous, &spec.seed_history, &out, l.seed, spec.known_exclusions)?;
        let recs = j_arr(&prov, "evidence")?;
        ok(recs.len() <= 126, "history must leave two import slots")?;
        check_history_depth(recs, &spec.seed_history, 0)?;
        let cur =
            recs.iter().map(|r| ev_entry(r).map(|(p, h)| (p, h.to_owned()))).collect::<Result<BTreeMap<_, _>>>()?;
        ok(evidence.is_empty() || evidence == cur, "evidence changed")?;
        evidence = cur;
    }
    if spec.known_exclusions {
        let doc = read_ev(&spec.seed_history)?;
        for r in j_arr(&doc["recovery_reconciliation"], "evidence")? {
            let (p, exp) = ev_entry(r)?;
            let p = p.canonicalize()?;
            ok(file_sha(&p)? == exp, "cited recovery evidence changed")?;
            let prev_ok = evidence.insert(p, exp.into()).is_none_or(|old| old == exp);
            ok(prev_ok, "recovery evidence has conflicting raw pins")?;
        }
    }
    check_isolated(&spec.output, &spec.previous, &evidence)?;
    let (executable_sha256, provider) = producer_id()?;
    let approved = assignments(&spec, &source_sha256, &executable_sha256, &provider)?;
    let snapshot = capture(&handoff, &spec)?;
    let mut plan = CpuCareRoundPlanV1 {
        schema_version: 1,
        kind: "serial-cpu-care-round".into(),
        spec,
        source_sha256,
        seed_evidence_sha256: evidence,
        executable_sha256,
        admission_checkout,
        admission_helpers_sha256,
        prior_provider_identity: provider,
        snapshot,
        assignments: approved,
        payload_sha256: [0; 32],
    };
    plan.payload_sha256 = plan.digest()?;
    plan.verify_inputs()?;
    Ok(plan)
}

fn write_once_bytes(path: &Path, expected: &[u8], err: &str) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            let same = m.is_file() && !m.file_type().is_symlink() && fs::read(path)? == expected;
            ok(same, err)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => admission::write_atomic_bytes(path, expected),
        Err(e) => Err(e.into()),
    }
}
fn write_once(path: &Path, value: &impl Serialize) -> Result<()> {
    let expected = serde_json::to_vec_pretty(&serde_json::to_value(value)?)?;
    write_once_bytes(path, &expected, "immutable round metadata changed")
}
fn verify_dispatch_evidence(output: &Path) -> Result<()> {
    let prov = ev_at(output, "care-seed-admission.json")?;
    for r in j_arr(&prov, "evidence")? {
        let (p, exp) = ev_entry(r)?;
        ok(file_sha(&p)? == exp, "dispatch history changed")?;
    }
    Ok(())
}
fn verify_round_state(plan: &CpuCareRoundPlanV1, inputs: &[CpuCooperativeRoundInput]) -> Result<()> {
    plan.verify_inputs()?;
    for input in inputs {
        verify_dispatch_evidence(&input.directory)?;
    }
    Ok(())
}
fn history_for(plan: &CpuCareRoundPlanV1, lane: &Path, atts: &[Value], snap: &Path) -> Result<Value> {
    let mut doc = read_ev(&plan.spec.seed_history)?;
    let h_sha = &plan.seed_evidence_sha256[&plan.spec.seed_history];
    let mut imports = vec![json!({"path":plan.spec.seed_history,"sha256":h_sha})];
    let ledger = lane.join(admission::LEDGER);
    if ledger.exists() {
        write_once_bytes(snap, &fs::read(&ledger)?, "ledger snapshot changed")?;
        imports.push(json!({"path":snap,"sha256":file_sha(snap)?}));
    }
    doc["imports"] = json!(imports);
    let ranges = doc["consumed_seed_ranges"].as_array_mut().ok_or("missing ranges")?;
    for a in atts {
        ranges.push(json!([a["seed"], a["seed"]]));
    }
    Ok(doc)
}
fn validate_attempts(plan: &CpuCareRoundPlanV1, lane: &Path, atts: &[Value]) -> Result<()> {
    ok(atts.len() <= plan.assignments.len(), "unplanned attempts")?;
    for (i, a) in atts.iter().enumerate() {
        let valid = a["collection"]["plan_sha256"] == json!(plan.payload_sha256)
            && a["collection"]["assignment"] == json!(plan.assignments[i])
            && a["output"] == json!(lane.join(&plan.assignments[i].collector_run_id));
        ok(valid, "round lane attempt differs from sealed recipe")?;
    }
    Ok(())
}
fn collect(plan: &CpuCareRoundPlanV1, idx: usize, output: PathBuf, history: PathBuf) -> Result<()> {
    let (l, a) = (&plan.spec.collectors[idx], &plan.assignments[idx]);
    let mut req = care_req(
        Some(plan.spec.previous.clone()),
        output,
        Some(history),
        l.seed,
        l.decisions,
        plan.spec.temperature,
        l.lesson,
    );
    req.known_exclusions = plan.spec.known_exclusions;
    req.record_diagnostic_replay = plan.spec.record_diagnostic_replay;
    let (cfg, mut ep) = prepare_care_episode(req)?;
    ep.s.collection_binding = Some((a.clone(), plan.payload_sha256));
    ep.s.explicit_deterministic_prior = true;
    let res = (|| -> Result<()> {
        let collected = collect_cpu_episode(cfg, &mut ep)?;
        let prior = ep.s.prior.as_ref().ok_or("prior missing")?;
        let same = prior.metrics.provider_identity == plan.prior_provider_identity;
        ok(same, "care round prior identity changed")?;
        collected.seal(a.clone())?;
        ep.s.reservation.as_mut().ok_or("no reservation")?.collected()?;
        Ok(())
    })();
    if let Err(err) = res {
        if let Some(r) = ep.s.reservation.as_mut() {
            if let Err(mark) = r.fail(&err.to_string()) {
                return Err(format!("{err}; retained for reconciliation: {mark}").into());
            }
        }
        return Err(err);
    }
    Ok(())
}

/// Run/resume exactly one serial frozen-source round. Complete collectors and
/// learner results are reused. Failed/unsealed lifetimes are never reset/retried.
pub fn run_cpu_care_round(plan: &CpuCareRoundPlanV1) -> Result<CpuCooperativeRoundResultV1> {
    plan.verify_inputs()?;
    let root = &plan.spec.output;
    check_isolated(root, &plan.spec.previous, &plan.seed_evidence_sha256)?;
    if root.exists() {
        let is_dir = !root.is_symlink() && root.is_dir();
        ok(is_dir, "round output must be a real directory")?;
        let mut has_work = false;
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let name = entry.file_name().into_string().map_err(|_| "non-UTF8 artifact")?;
            let allowed = matches!(
                name.as_str(),
                PLAN_FILE | OWNER_FILE | "histories" | "collectors" | "learner" | "central-plan.json"
            ) || ((name.starts_with("care-round-plan.") || name.starts_with("central-plan."))
                && name.ends_with(".pending"));
            ok(allowed, "foreign artifact in round output")?;
            ok(!entry.file_type()?.is_symlink(), "round artifact symlink")?;
            has_work |= matches!(name.as_str(), "collectors" | "learner");
        }
        ok(root.join(PLAN_FILE).exists() || !has_work, "missing recipe")?;
    } else {
        fs::create_dir_all(root)?;
    }
    let owner_path = root.join(OWNER_FILE);
    ok(!owner_path.is_symlink(), "owner file is a symlink")?;
    let mut opts = OpenOptions::new();
    let owner = opts.read(true).write(true).create(true).truncate(false).open(owner_path)?;
    owner.try_lock().map_err(|e| format!("round owner lock unavailable: {e}"))?;
    write_once(&root.join(PLAN_FILE), plan)?;
    let (lane, histories) = (root.join("collectors"), root.join("histories"));
    fs::create_dir_all(&lane)?;
    fs::create_dir_all(&histories)?;
    let (mut inputs, mut members) = (Vec::new(), Vec::new());
    for (idx, a) in plan.assignments.iter().enumerate() {
        plan.verify_inputs()?;
        let id = &a.collector_run_id;
        let out = lane.join(id);
        let hist = histories.join(format!("{id}.json"));
        let snap = histories.join(format!("{id}.ledger.json"));
        let mut atts = admission::collection_attempts(&lane)?;
        validate_attempts(plan, &lane, &atts)?;
        if atts.get(idx).is_some_and(|x| x["status"] == "pending") {
            let sealed = out.join(CPU_COLLECTOR_COMMIT_FILE).is_file();
            ok(sealed, "unsealed interrupted life; reconcile explicitly")?;
            admission::reconcile(&lane)?;
            atts = admission::collection_attempts(&lane)?;
        }
        if let Some(att) = atts.get(idx) {
            ok(att["status"] == "collected", "failed attempt excluded")?;
        } else {
            ok(!out.exists(), "existing care life never overwritten")?;
            write_once(&hist, &history_for(plan, &lane, &atts, &snap)?)?;
            collect(plan, idx, out.clone(), hist.clone())?;
        }
        admission::validate_collected_attempt(&lane, &out, a, plan.payload_sha256)?;
        let hist_ok = ev_at(&out, "care-seed-admission.json")?["history_sha256"] == file_sha(&hist)?;
        ok(hist_ok, "care round dispatch history changed")?;
        verify_dispatch_evidence(&out)?;
        let snap_ok = read_cpu_collector_output(&out)?.snapshot == plan.snapshot;
        ok(snap_ok, "care collector source snapshot changed")?;
        let commit = Sha256::digest(fs::read(out.join(CPU_COLLECTOR_COMMIT_FILE))?).into();
        members.push(CpuCooperativeRoundMemberV1 { assignment: a.clone(), collector_commit_sha256: commit });
        inputs.push(CpuCooperativeRoundInput { collector_run_id: id.clone(), directory: out });
    }
    let handoff = plan.spec.previous.join("training-handoff.json");
    let central = CpuCooperativeRoundPlanV1::seal(
        format!("care-{}", &plan.executable_sha256[..16]),
        Sha256::digest(fs::read(&handoff)?).into(),
        plan.snapshot.clone(),
        ppo_cfg(plan.spec.temperature),
        plan.spec.window_ticks,
        plan.spec.burn_in,
        plan.spec.effective_batch_size,
        members,
    )?;
    write_once(&root.join("central-plan.json"), &central)?;
    verify_round_state(plan, &inputs)?;
    let result = run_cpu_cooperative_round(&handoff, &central, &inputs, &root.join("learner"))?;
    verify_round_state(plan, &inputs)?;
    drop(owner);
    Ok(result)
}

/// Compact CLI/automation result; full checkpoint arrays stay in the receipt.
pub fn cpu_care_round_summary(result: &CpuCooperativeRoundResultV1, directory: &Path) -> Value {
    json!({"mode":"serial-cpu-care-round","result":directory.join(CPU_COOPERATIVE_ROUND_RESULT_FILE),
        "source_policy_version":result.source_handoff.policy_version,
        "policy_version":result.output_handoff.policy_version,
        "actor_optimizer_step":result.output_handoff.actor.optimizer_step,
        "value_optimizer_step":result.output_handoff.value.optimizer_step,
        "training_rows":result.training_rows,"windows":result.windows,
        "completed_epochs":result.update.completed_epochs,"stopped_for_kl":result.update.stopped_for_kl,
        "comparison_role":"serial-collection-parity-control","promotion":"none"})
}
