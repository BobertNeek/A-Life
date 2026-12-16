//! Teacher/prior-removed assessment of an explicitly selected native CPU source.
//! Ordinary private learning and biology continue; offline founder/critic updates,
//! learner shards, accepted-source selection and promotion are never performed.
use super::*;
use crate::foundation_training_cycle::admit_native_cpu_care_assessment_seed;
use alife_training::{resolve_isolated_training_output, FoundationTrainingHandoffV1};
use serde::{Deserialize, Serialize};

pub const CPU_CARE_EVALUATION_FILE: &str = "care-evaluation.json";
const FORBIDDEN_EVAL_FILES: &str =
    "collector-shard.json collector-commit.json cpu-cycle.json trained.alife-foundation training-handoff.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCareEvaluationRequest {
    pub previous: PathBuf,
    pub output: PathBuf,
    pub seed_history: PathBuf,
    pub seed: u64,
    pub decisions: usize,
    pub temperature: f32,
    pub lesson: FoundationTeacherLesson,
    #[serde(default, skip_serializing_if = "FoundationFoodNeedCondition::is_newborn")]
    pub food_need_condition: FoundationFoodNeedCondition,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_offset: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<CpuCareLayout>,
    #[serde(default)]
    pub known_exclusions: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluationReceipt {
    schema_version: u16,
    request: CpuCareEvaluationRequest,
    input_sha256: BTreeMap<PathBuf, String>,
    artifacts: BTreeMap<String, String>,
    result: Value,
    payload_sha256: [u8; 32],
}
impl EvaluationReceipt {
    fn digest(&self) -> Result<[u8; 32]> {
        let body = (self.schema_version, &self.request, &self.input_sha256, &self.artifacts, &self.result);
        sha_json(b"ALIFE-CPU-CARE-EVALUATION-V1", &body)
    }
}

pub(super) fn ensure_no_teacher(world: &alife_world::HeadlessWorld) -> Result<()> {
    let clean = world.entity_id("nursery-teacher").is_none()
        && world.audible_utterances().iter().all(|u| u.source_kind != alife_core::UtteranceSourceKind::Teacher);
    ok(clean, "assessment contains a teacher actor or utterance")
}
pub(super) fn teacher_heard(frame: &alife_core::PerceptionFrame) -> bool {
    let tokens = &frame.sensory().language_context.heard_tokens;
    tokens.iter().flatten().any(|t| t.source_kind == alife_core::UtteranceSourceKind::Teacher)
}
fn read_bounded<T: DeserializeOwned>(dir: &Path, name: &str) -> Result<T> {
    let path = dir.join(name);
    let small = fs::symlink_metadata(&path)?.len() <= 64 * 1024 * 1024;
    ok(small, "assessment JSON exceeds 64 MiB")?;
    file_sha(&path)?;
    Ok(serde_json::from_reader(std::io::BufReader::new(fs::File::open(path)?))?)
}
fn inventory(root: &Path) -> Result<BTreeMap<String, String>> {
    fn visit(root: &Path, dir: &Path, out: &mut BTreeMap<String, String>, depth: usize) -> Result<()> {
        ok(depth <= 128 && out.len() <= 65_536, "inventory limit")?;
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let (path, kind) = (entry.path(), entry.file_type()?);
            ok(!kind.is_symlink(), "assessment archive has symlink")?;
            if kind.is_dir() {
                visit(root, &path, out, depth + 1)?;
            } else if kind.is_file() {
                let rel = path.strip_prefix(root)?.to_str().ok_or("non-UTF8")?.replace('\\', "/");
                if rel != CPU_CARE_EVALUATION_FILE {
                    out.insert(rel, file_sha(&path)?);
                }
            } else {
                return Err("nonregular assessment artifact".into());
            }
        }
        Ok(())
    }
    let sym = fs::symlink_metadata(root)?.file_type().is_symlink();
    ok(!sym, "assessment output cannot be a symlink")?;
    let mut out = BTreeMap::new();
    visit(root, root, &mut out, 0)?;
    Ok(out)
}
fn input_pins(
    req: &CpuCareEvaluationRequest,
    files: &BTreeMap<String, Vec<u8>>,
    prov: &Value,
) -> Result<BTreeMap<PathBuf, String>> {
    let mut pins: BTreeMap<_, _> = files.iter().map(|(n, b)| (req.previous.join(n), sha(b))).collect();
    pins.insert(req.seed_history.clone(), file_sha(&req.seed_history)?);
    for ev in j_arr(prov, "evidence")? {
        let (p, exp) = (PathBuf::from(j_str(ev, "path")?), j_str(ev, "sha256")?);
        ok(file_sha(&p)? == exp, "assessment seed evidence changed")?;
        pins.insert(p, exp.into());
    }
    Ok(pins)
}
fn metrics(
    req: &CpuCareEvaluationRequest,
    src: &FoundationTrainingHandoffV1,
    pins: &BTreeMap<PathBuf, String>,
    ep: &Value,
    after: (&str, &str),
) -> Result<Value> {
    let src_pins: BTreeMap<_, _> = pins
        .iter()
        .filter_map(|(p, h)| {
            Some((p.strip_prefix(&req.previous).ok()?.to_string_lossy().replace('\\', "/"), h.clone()))
        })
        .collect();
    let nav = if req.lesson == FoundationTeacherLesson::ObstacleNavigation {
        ep["lesson_completed"].clone()
    } else {
        Value::Null
    };
    let mut res = json!({"mode":"native-cpu-care-assessment","backend":"native-cpu",
        "result":req.output.join(CPU_CARE_EVALUATION_FILE),"lesson":req.lesson,"seed":req.seed,
        "decisions":req.decisions,"evaluated_decisions":req.decisions,"bootstrap_decisions":1,
        "source_policy_version":src.policy_version,"policy_version":src.policy_version,
        "actor_optimizer_step":src.actor.optimizer_step,"value_optimizer_step":src.value.optimizer_step,
        "source_sha256":src_pins,"input_sha256":pins,"lesson_completed":ep["lesson_completed"],
        "evaluated_nourished_meals":ep["evaluated_nourished_meals"],
        "ordinary_acquisition_events":ep["evaluated_ordinary_acquisitions"],
        "consumption_events":ep["evaluated_consumptions"],"navigation_completed":nav,
        "teacher_present":false,"teacher_cue_frames":0,"semantic_prior_enabled":false,
        "actor_checkpoint_unchanged":true,"value_checkpoint_unchanged":true,
        "actor_checkpoint_before_sha256":sha_val(&src.actor)?,"actor_checkpoint_after_sha256":after.0,
        "value_checkpoint_before_sha256":sha_val(&src.value)?,"value_checkpoint_after_sha256":after.1,
        "offline_actor_optimizer_updates":0,"offline_value_optimizer_updates":0,
        "offline_learning_disabled":true,"private_waking_learning":"ordinary","promotion":"none",
        "trace":req.output.join("care-trace.json"),"private_checkpoint":cpu_private_checkpoint_path(&req.output)?});
    add_unknown_freshness_context(&mut res, req.known_exclusions);
    Ok(res)
}
fn matches_completed_result(actual: &Value, mut expected: Value, known_exclusions: bool) -> bool {
    let omit = known_exclusions && UNKNOWN_FRESHNESS_CONTEXT_FIELDS.iter().all(|f| actual.get(*f).is_none());
    if omit {
        if let Some(obj) = expected.as_object_mut() {
            for f in UNKNOWN_FRESHNESS_CONTEXT_FIELDS {
                obj.remove(f);
            }
        }
    }
    actual == &expected
}
fn verify_recovery(
    req: &CpuCareEvaluationRequest,
    src: &FoundationTrainingHandoffV1,
) -> Result<(Value, String, String)> {
    let actor: alife_training::FoundationTrainerCheckpoint =
        read_bounded(&req.output, "collection-actor-checkpoint.json")?;
    let value: alife_training::PpoValueHeadCheckpoint = read_bounded(&req.output, "initial-value-checkpoint.json")?;
    let (ah, vh) = (sha_val(&actor)?, sha_val(&value)?);
    let same_cp = ah == sha_val(&src.actor)? && vh == sha_val(&src.value)?;
    ok(same_cp, "assessment changed full actor/critic state")?;
    let c = src.clone().admit()?;
    let founder = CpuFoundationTrainer::from_checkpoint(c.phenotype, c.foundation, actor)?;
    let bytes = read_cpu_private_checkpoint_bytes(&req.output, 64 * 1024 * 1024)?;
    let host = CpuCanonicalHost::from_checkpoint(serde_json::from_slice(&bytes)?, &founder)?;
    ensure_no_teacher(host.world())?;
    let prior: Value = read_bounded(&req.output, "care-prior-lives.json")?;
    let prior_ok = prior["provider_identity"].is_null()
        && prior["lives"].as_object().is_some_and(|l| l.is_empty())
        && prior["world_tick"] == json!(host.world().tick());
    ok(prior_ok, "assessment retained prior state or tick mismatch")?;
    let ep: Value = read_bounded(&req.output, "care-episode.json")?;
    if !req.food_need_condition.is_newborn() || ep.get("food_need_initialization").is_some() {
        let att = json!({"lesson":req.lesson,"food_need_condition":req.food_need_condition});
        admission::validate_food_need_condition(&att, &ep)?;
    }
    let att = json!({"lesson":req.lesson,"food_offset":req.food_offset,"layout":req.layout});
    admission::validate_food_offset_binding(&att, &ep)?;
    let trace: Value = read_bounded(&req.output, "care-trace.json")?;
    let rows = j_arr(&trace, "rows")?;
    let tr_ok = rows.len() == req.decisions + 1
        && ep["semantic_prior_enabled"] == false
        && ep["teacher_cue_frames"] == 0
        && ep["evaluated_decisions"] == req.decisions
        && rows.iter().enumerate().all(|(i, r)| {
            r["loss_row"] == false && r["teacher_heard"] == false && r["evaluation_row"] == (i < req.decisions)
        });
    ok(tr_ok, "assessment dose/teacher/prior/loss boundary invalid")?;
    let clean = FORBIDDEN_EVAL_FILES.split(' ').all(|n| !req.output.join(n).exists());
    ok(clean, "assessment cannot be a reusable trained source")?;
    Ok((ep, ah, vh))
}

/// Evaluate one explicitly admitted holdout using a fresh private body/prior
/// lifetime namespace. A completed exact result is read-only reusable; any other
/// existing output is preserved and refused, never resumed or overwritten.
pub fn evaluate_cpu_care(mut request: CpuCareEvaluationRequest) -> Result<Value> {
    check_geometry(request.lesson, request.food_offset, request.layout.as_ref(), request.food_need_condition)?;
    request.previous = request.previous.canonicalize()?;
    request.seed_history = request.seed_history.canonicalize()?;
    let source = read_cpu_founder_source(&request.previous)?;
    let keep = [&request.previous, &request.seed_history].map(PathBuf::as_path);
    request.output = resolve_isolated_training_output(&request.output, keep)?;
    let mut c_req = care_req(
        Some(request.previous.clone()),
        request.output.clone(),
        Some(request.seed_history.clone()),
        request.seed,
        request.decisions,
        request.temperature,
        request.lesson,
    );
    c_req.food_need_condition = request.food_need_condition;
    c_req.food_offset = request.food_offset;
    c_req.layout = request.layout.clone();
    c_req.known_exclusions = request.known_exclusions;
    let (mut cfg, mut ep) = prepare_care_episode(c_req)?;
    let admit = |r: &CpuCareEvaluationRequest| {
        admit_native_cpu_care_assessment_seed(&r.previous, &r.seed_history, &r.output, r.seed, r.known_exclusions)
    };
    let prov = admit(&request)?;
    let pins = input_pins(&request, &source.files, &prov)?;
    let all_keep = std::iter::once(request.previous.as_path()).chain(pins.keys().map(PathBuf::as_path));
    request.output = resolve_isolated_training_output(&request.output, all_keep)?;
    cfg.output = request.output.clone();
    if request.output.exists() {
        let r: EvaluationReceipt = read_bounded(&request.output, CPU_CARE_EVALUATION_FILE)
            .map_err(|e| format!("existing assessment unsealed or damaged: {e}"))?;
        let sealed = r.schema_version == 1
            && r.request == request
            && r.input_sha256 == pins
            && r.payload_sha256 == r.digest()?
            && r.artifacts == inventory(&request.output)?;
        ok(sealed, "assessment request/input/archive changed")?;
        let (ep_doc, ah, vh) = verify_recovery(&request, &source.handoff)?;
        let exp = metrics(&request, &source.handoff, &pins, &ep_doc, (&ah, &vh))?;
        let same = matches_completed_result(&r.result, exp, request.known_exclusions);
        ok(same, "assessment result differs from recovery evidence")?;
        check_hashes(None, &pins, "assessment source/history changed")?;
        return Ok(r.result);
    }
    ep.s.assessment = true;
    let collected = collect_cpu_episode(cfg, &mut ep)?;
    let (ah, vh) = (sha_val(&collected.actor_checkpoint())?, sha_val(&collected.value_checkpoint())?);
    let same = ah == sha_val(&source.handoff.actor)? && vh == sha_val(&source.handoff.value)?;
    ok(same, "assessment mutated offline actor/critic checkpoints")?;
    let (ep_doc, rah, rvh) = verify_recovery(&request, &source.handoff)?;
    ok(rah == ah && rvh == vh, "recovery differs from checkpoints")?;
    let result = metrics(&request, &source.handoff, &pins, &ep_doc, (&ah, &vh))?;
    check_hashes(None, &pins, "assessment source/history changed")?;
    ok(prov == admit(&request)?, "admission changed during eval")?;
    let mut receipt = EvaluationReceipt {
        schema_version: 1,
        request: request.clone(),
        input_sha256: pins,
        artifacts: inventory(&request.output)?,
        result: result.clone(),
        payload_sha256: [0; 32],
    };
    receipt.payload_sha256 = receipt.digest()?;
    let rec_val = serde_json::to_value(&receipt)?;
    admission::write_atomic(&request.output.join(CPU_CARE_EVALUATION_FILE), &rec_val)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assessment_removes_teacher_and_prior_but_preserves_real_private_outcomes_and_full_optimizers() {
        struct Fixture(PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let now = std::time::SystemTime::now();
        let ns = now.duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("alife-care-assessment-{}-{ns}", std::process::id()));
        let fixture = Fixture(dir);
        fs::create_dir(&fixture.0).unwrap();
        let source = fixture.0.join("explicit-synthetic-source");
        let mut c_req = care_req(None, source.clone(), None, 0x93_51, 2, 1., FoundationTeacherLesson::EatHeldFood);
        c_req.fixture = true;
        let (cfg, mut ep) = prepare_care_episode(c_req).unwrap();
        ep.s.explicit_deterministic_prior = true;
        run_cpu_continuation(cfg, &mut ep).unwrap();
        let fsrc = read_cpu_founder_source(&source).unwrap();
        assert!(fsrc.handoff.actor.optimizer_step > 0);
        assert!(fsrc.handoff.actor.first_moment.iter().any(|m| *m != 0.));
        let source_before = inventory(&source).unwrap();
        let history = fixture.0.join("assessment-history.json");
        let pins: BTreeMap<_, _> =
            SOURCE_CORE_FILES.split(' ').map(|n| (n, file_sha(&source.join(n)).unwrap())).collect();
        let hdoc = json!({"schema":1,"kind":"mixed-care-seed-history","complete":true,
            "evidence":"Explicit disposable CPU fixture only; no retained lineage or historical freshness is qualified",
            "source_sha256":pins,"consumed_seed_ranges":[[0x93_51,0x93_51]],
            "reserved_seed_ranges":[],"assessment_seeds":[0x93_52],"imports":[]});
        fs::write(&history, serde_json::to_vec(&hdoc).unwrap()).unwrap();
        let history_before = fs::read(&history).unwrap();
        let req = CpuCareEvaluationRequest {
            food_need_condition: FoundationFoodNeedCondition::default(),
            food_offset: None,
            layout: None,
            previous: source.clone(),
            output: fixture.0.join("assessment"),
            seed_history: history.clone(),
            seed: 0x93_52,
            decisions: 2,
            temperature: 1.,
            lesson: FoundationTeacherLesson::EatHeldFood,
            known_exclusions: false,
        };
        let result = evaluate_cpu_care(req.clone()).unwrap();
        let exp = json!({"teacher_present":false,"teacher_cue_frames":0,"semantic_prior_enabled":false,
            "offline_actor_optimizer_updates":0,"offline_value_optimizer_updates":0,
            "policy_version":fsrc.handoff.policy_version});
        assert!(json_eq(&result, exp));
        let actor: alife_training::FoundationTrainerCheckpoint =
            read_bounded(&req.output, "collection-actor-checkpoint.json").unwrap();
        let value: alife_training::PpoValueHeadCheckpoint =
            read_bounded(&req.output, "initial-value-checkpoint.json").unwrap();
        assert_eq!(actor, fsrc.handoff.actor);
        assert_eq!(value, fsrc.handoff.value);
        let c = fsrc.handoff.clone().admit().unwrap();
        let founder = CpuFoundationTrainer::from_checkpoint(c.phenotype, c.foundation, actor).unwrap();
        let cp: CpuCanonicalCheckpoint = read_cpu_private_checkpoint(&req.output).unwrap();
        assert!(cp.residents.iter().any(|r| r.neural.eligibility.iter().any(|t| *t != 0.)));
        let host = CpuCanonicalHost::from_checkpoint(cp, &founder).unwrap();
        ensure_no_teacher(host.world()).unwrap();
        assert!(host.world().entity_id("nursery-teacher").is_none());
        let prior: Value = read_bounded(&req.output, "care-prior-lives.json").unwrap();
        assert!(prior["provider_identity"].is_null());
        assert_eq!(prior["lives"], json!({}));
        let traces: Value = read_bounded(&req.output, "care-trace.json").unwrap();
        let rows = traces["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for (i, row) in rows.iter().enumerate() {
            assert!(json_eq(row, json!({"evaluation_row":i<2,"loss_row":false,"teacher_heard":false})));
            let outcome: alife_core::PostActionOutcome = j_as(&row["outcome"]).unwrap();
            assert!(outcome.measured_physiology.is_some());
            assert!(row["lesson_target_ownership_before_decision"].is_object());
            assert!(row["lesson_target_ownership_after_outcome"].is_object());
        }
        let meals = rows[..2].iter().filter(|r| r["nourished_meal"] == true).count();
        assert_eq!(result["evaluated_nourished_meals"], meals);
        let completed = inventory(&req.output).unwrap();
        let eval_path = req.output.join(CPU_CARE_EVALUATION_FILE);
        let receipt = fs::read(&eval_path).unwrap();
        assert_eq!(evaluate_cpu_care(req.clone()).unwrap(), result);
        assert_eq!(inventory(&req.output).unwrap(), completed);
        assert_eq!(fs::read(&eval_path).unwrap(), receipt);
        assert_eq!(inventory(&source).unwrap(), source_before);
        assert_eq!(fs::read(&history).unwrap(), history_before);
        assert!(read_cpu_collector_output(&req.output).is_err());
        let preserved = fixture.0.join("preserved-completed-evaluation.json");
        fs::rename(&eval_path, &preserved).unwrap();
        assert!(evaluate_cpu_care(req.clone()).is_err());
        assert_eq!(inventory(&req.output).unwrap(), completed);
        assert_eq!(fs::read(preserved).unwrap(), receipt);
    }
}
