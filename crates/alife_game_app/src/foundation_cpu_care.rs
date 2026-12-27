//! CPU care episodes reuse the native lesson world, prior and outcome observer.
use crate::foundation_training::{
    care_meal_completed, close_foundation_navigation_gate_in_world, configure_foundation_scenario_with_food_need,
    expose_foundation_teacher_cue,
    food_outcome::{ownership, FoodOutcomeObservation, FoodOwnershipSnapshot},
    grounded_navigation_completed, heard_foundation_teacher_cue, outcome_consumed, relocate_unheld_foundation_food,
    teacher_outcome_blocked, teacher_outcome_moved, write_foundation_lesson_prior_readiness, FoundationScenarioSetup,
};
use crate::gpu_live_runtime::semantic_prior::RuntimeSemanticPrior;
use crate::{FoundationFoodNeedCondition, FoundationFoodOutcome, FoundationTeacherLesson};
use alife_core::{
    ExperienceSequenceId, OrganismId, PerceptionFrameDraft, ScaffoldContractError, Validate, Vec3f, WorldEntityId,
};
use alife_training::native_receipt::sha256 as sha;
use alife_training::native_receipt::sha256_file;
use alife_training::{cpu::*, PpoConfig};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

mod admission;
mod evaluation;
mod founder;
mod layout;
mod round;
pub use evaluation::*;
pub use founder::{initialize_cpu_care_founder, initialize_cpu_care_founder_for_profile};
pub use layout::CpuCareLayout;
pub use round::*;
type Result<T> = CpuContinuationResult<T>;

pub const CPU_CARE_FRESHNESS_UNKNOWN_CLAIM_SCOPE: &str =
    "historical freshness unknown; disclosed exclusions only; no claim of unseen-seed generalization or synergy";
const UNKNOWN_FRESHNESS_CONTEXT_FIELDS: [&str; 3] = ["known_exclusions", "seed_admission", "claim_scope"];
const SOURCE_CORE_FILES: &str = "cpu-cycle.json trained.alife-foundation actor-checkpoint.json value-checkpoint.json";
const CARE_BASE_ARTIFACTS: &str = "care-trace.json care-prior-lives.json care-episode.json collection-policy.alife-foundation collection-compiler-inputs.json collection-actor-checkpoint.json initial-value-checkpoint.json";

fn ok(c: bool, msg: &str) -> Result<()> {
    if !c {
        return Err(msg.into());
    }
    Ok(())
}
fn json_eq(a: &Value, e: Value) -> bool {
    e.as_object().is_some_and(|m| m.iter().all(|(k, v)| a[k] == *v))
}
fn j_str<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str().ok_or_else(|| format!("missing {k}").into())
}
fn j_u64(v: &Value, k: &str) -> Result<u64> {
    v[k].as_u64().ok_or_else(|| format!("missing {k}").into())
}
fn j_arr<'a>(v: &'a Value, k: &str) -> Result<&'a Vec<Value>> {
    v[k].as_array().ok_or_else(|| format!("missing {k}").into())
}
fn j_obj<'a>(v: &'a Value, k: &str) -> Result<&'a Map<String, Value>> {
    v[k].as_object().ok_or_else(|| format!("missing {k}").into())
}
fn j_as<T: DeserializeOwned>(v: &Value) -> Result<T> {
    Ok(serde_json::from_value(v.clone())?)
}
fn sha_json(domain: &[u8], v: &impl Serialize) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    h.update(domain);
    serde_json::to_writer(&mut h, v)?;
    Ok(h.finalize().into())
}
fn sha_val(v: &impl Serialize) -> Result<String> {
    let mut h = Sha256::new();
    serde_json::to_writer(&mut h, v)?;
    Ok(format!("{:x}", h.finalize()))
}
fn file_sha(p: &Path) -> Result<String> {
    let m = fs::symlink_metadata(p)?;
    ok(m.is_file() && !m.file_type().is_symlink(), "bad file")?;
    let (mut f, mut h) = (fs::File::open(p)?, Sha256::new());
    ok(io::copy(&mut f, &mut h)? == m.len(), "file changed")?;
    Ok(format!("{:x}", h.finalize()))
}
fn check_hashes<K: AsRef<Path>>(base: Option<&Path>, map: &BTreeMap<K, String>, msg: &str) -> Result<()> {
    for (k, exp) in map {
        let p = base.map_or_else(|| k.as_ref().to_path_buf(), |b| b.join(k.as_ref()));
        ok(file_sha(&p)? == *exp, msg)?;
    }
    Ok(())
}
fn hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn read_ev(p: &Path) -> Result<Value> {
    Ok(crate::foundation_training_cycle::read_native_cpu_care_evidence(p)?.1)
}
fn ev_at(dir: &Path, name: &str) -> Result<Value> {
    read_ev(&dir.join(name))
}
fn json_at<T: DeserializeOwned>(dir: &Path, name: &str) -> Result<T> {
    Ok(serde_json::from_slice(&fs::read(dir.join(name))?)?)
}
fn sha_at(dir: &Path, name: &str) -> Result<String> {
    Ok(sha256_file(dir.join(name))?)
}
fn ppo_cfg(temperature: f32) -> PpoConfig {
    PpoConfig { temperature, ..Default::default() }
}
fn private_name(out: &Path) -> Result<String> {
    let p = cpu_private_checkpoint_path(out)?;
    Ok(p.file_name().and_then(|s| s.to_str()).ok_or("bad path")?.into())
}
fn merge_json(dst: &mut Value, patch: Value) {
    if let (Some(d), Value::Object(s)) = (dst.as_object_mut(), patch) {
        d.extend(s);
    }
}
fn is_care_lesson(l: FoundationTeacherLesson) -> bool {
    use FoundationTeacherLesson as L;
    matches!(l, L::EatHeldFood | L::EatReachableFood | L::Feeding | L::ObstacleNavigation | L::RelocatedFood)
}
fn is_rich_lesson(l: FoundationTeacherLesson) -> bool {
    matches!(l, FoundationTeacherLesson::EatHeldFood | FoundationTeacherLesson::EatReachableFood)
}
fn founder_entity(w: &alife_world::HeadlessWorld) -> Result<(OrganismId, WorldEntityId)> {
    w.organism_entity_ids().first().copied().ok_or_else(|| "founder missing".into())
}
fn entity_pos(w: &alife_world::HeadlessWorld, id: WorldEntityId) -> Result<Vec3f> {
    Ok(w.entity(id).ok_or("entity missing")?.position)
}
fn add_unknown_freshness_context(v: &mut Value, known_exclusions: bool) {
    if known_exclusions {
        let ctx = json!({"known_exclusions":true,
            "seed_admission":{"policy":"known-exclusions","historical_freshness":"unknown"},
            "claim_scope":CPU_CARE_FRESHNESS_UNKNOWN_CLAIM_SCOPE});
        merge_json(v, ctx);
    }
}
fn check_geometry(
    l: FoundationTeacherLesson,
    off: Option<[f32; 2]>,
    lay: Option<&CpuCareLayout>,
    need: FoundationFoodNeedCondition,
) -> Result<()> {
    validate_food_offset(l, off)?;
    if let Some(layout) = lay {
        layout.validate(l, off)?;
    }
    need.validate_lesson(Some(l))?;
    Ok(())
}
fn care_req(
    previous: Option<PathBuf>,
    output: PathBuf,
    seed_history: Option<PathBuf>,
    seed: u64,
    decisions: usize,
    temperature: f32,
    lesson: FoundationTeacherLesson,
) -> CpuCareRequest {
    CpuCareRequest {
        previous,
        output,
        seed,
        decisions,
        temperature,
        lesson,
        food_need_condition: FoundationFoodNeedCondition::default(),
        food_offset: None,
        layout: None,
        seed_history,
        known_exclusions: false,
        record_diagnostic_replay: false,
        fixture: false,
    }
}

pub struct CpuCareRequest {
    pub previous: Option<PathBuf>,
    pub output: PathBuf,
    pub seed: u64,
    pub decisions: usize,
    pub temperature: f32,
    pub lesson: FoundationTeacherLesson,
    pub food_need_condition: FoundationFoodNeedCondition,
    /// Optional world X/Z displacement from the founder; feeding only.
    pub food_offset: Option<[f32; 2]>,
    pub layout: Option<CpuCareLayout>,
    pub seed_history: Option<PathBuf>,
    pub known_exclusions: bool,
    /// Optional bulky debug recording; the in-memory training rows are unchanged.
    pub record_diagnostic_replay: bool,
    /// Development fixtures only; this never imports a retained policy.
    pub fixture: bool,
}

pub fn reconcile_cpu_care_attempt(lane: &Path) -> Result<Value> {
    admission::reconcile(lane)
}
pub fn validate_cpu_care_output(output: &Path) -> Result<Value> {
    let receipt = ev_at(output, "cpu-cycle.json")?;
    admission::validate_care_output(output, &receipt)?;
    Ok(receipt)
}
pub(crate) fn trained_care_meal_completed(
    summary: &FoundationFoodOutcome,
    train_rows: usize,
    meal_rows: &[usize],
) -> bool {
    meal_rows.iter().any(|r| *r < train_rows) && care_meal_completed(Some(summary), summary.organism, summary.target)
}
/// Keep authored geometry bounded and distinct from immediate held-food lessons.
pub(crate) fn validate_food_offset(lesson: FoundationTeacherLesson, offset: Option<[f32; 2]>) -> Result<()> {
    if let Some([x, z]) = offset {
        let valid = lesson == FoundationTeacherLesson::Feeding
            && x.is_finite()
            && z.is_finite()
            && (0.5..=8.0).contains(&x.hypot(z));
        ok(valid, "food_offset requires feeding and 0.5..=8m")?;
    }
    Ok(())
}
fn prepare_care_episode(req: CpuCareRequest) -> Result<(CpuContinuationConfig, CareEpisode)> {
    let hist =
        if req.fixture { !req.known_exclusions && req.seed_history.is_none() } else { req.seed_history.is_some() };
    let valid = is_care_lesson(req.lesson) && (1..=128).contains(&req.decisions) && hist;
    ok(valid, "invalid care lesson, dose, or seed history")?;
    check_geometry(req.lesson, req.food_offset, req.layout.as_ref(), req.food_need_condition)?;
    let cfg = CpuContinuationConfig {
        previous: req.previous.clone(),
        output: req.output.clone(),
        seed: req.seed,
        ticks: req.decisions + 1,
        temperature: req.temperature,
        fixture: req.fixture,
    };
    Ok((cfg, CareEpisode { request: req, s: CareState::default() }))
}
pub fn run_cpu_care(request: CpuCareRequest) -> Result<Value> {
    run_cpu_care_with_replay_execution(request, CpuReplayExecution::Reference)
}
/// Explicit CPU training replay scheduling; collection and admission stay unchanged.
pub fn run_cpu_care_with_replay_execution(request: CpuCareRequest, execution: CpuReplayExecution) -> Result<Value> {
    let (config, mut ep) = prepare_care_episode(request)?;
    let res = run_cpu_continuation_with_replay_execution(config, &mut ep, execution);
    if let Some(r) = ep.s.reservation.as_mut() {
        match &res {
            Ok(receipt) => r.accept(receipt)?,
            Err(error) => r.fail(&error.to_string())?,
        }
    }
    res
}

#[derive(Default)]
struct CareState {
    scenario: Option<FoundationScenarioSetup>,
    prior: Option<RuntimeSemanticPrior>,
    summary: Option<FoundationFoodOutcome>,
    ownership_before: Option<FoodOwnershipSnapshot>,
    traces: Vec<Value>,
    meal_rows: Vec<usize>,
    navigation_rows: Vec<(bool, bool, bool)>,
    relocation_row: Option<usize>,
    relocation_target: Option<Vec3f>,
    cue_frames: usize,
    generic_consumed: usize,
    reservation: Option<admission::CareSeedReservation>,
    collection_binding: Option<(CpuCollectorAssignmentV1, [u8; 32])>,
    explicit_deterministic_prior: bool,
    assessment: bool,
}
struct CareEpisode {
    request: CpuCareRequest,
    s: CareState,
}
impl CareEpisode {
    fn tag_row(row: &mut Value, i: usize, train_rows: usize, assessment: bool) {
        row["loss_row"] = json!(!assessment && i < train_rows);
        if assessment {
            row["evaluation_row"] = json!(i < train_rows);
            row["bootstrap_row"] = json!(i >= train_rows);
            row["teacher_heard"] = json!(false);
        }
    }
    fn private_life_archive(&self, host: &CpuCanonicalHost, out: &Path) -> Result<(String, Value)> {
        let policy_sha = sha_at(out, "collection-policy.alife-foundation")?;
        let mut lives = BTreeMap::new();
        if let Some(prior) = self.s.prior.as_ref() {
            for rec in host.world().organism_registry().iter() {
                let id = rec.organism_id().raw();
                lives.insert(id, prior.snapshot(id)?);
            }
        }
        let archive = json!({"schema":1,"collection_policy_sha256":policy_sha,
            "provider_identity":self.s.prior.as_ref().map(|p| &p.metrics.provider_identity),
            "world_tick":host.world().tick(),"lives":lives,
            "restore_contract":"restore host checkpoint under collection policy and restore_life for the same organism before further dispatch"});
        Ok((policy_sha, archive))
    }
}

impl CpuEpisodeHooks for CareEpisode {
    fn preserve_collection_recovery(
        &mut self,
        host: &CpuCanonicalHost,
        _founder: &CpuFoundationTrainer,
        out: &Path,
    ) -> Result<()> {
        let (_, archive) = self.private_life_archive(host, out)?;
        admission::write_atomic(&out.join("care-prior-lives.json"), &archive)
            .map_err(|e| format!("care prior recovery archive at {} failed: {e}", out.display()))?;
        if self.s.assessment {
            let (d, s) = (self.request.decisions, &self.s);
            let mut rows = s.traces.clone();
            for (i, r) in rows.iter_mut().enumerate() {
                Self::tag_row(r, i, d, true);
            }
            let tr = json!({"schema":1,"backend":"native-cpu","lesson":self.request.lesson,
                "complete":false,"recovery_prefix":true,"world_tick":host.world().tick(),"rows":rows});
            admission::write_atomic(&out.join("care-trace.json"), &tr)?;
        }
        Ok(())
    }
    fn decision_budget(&self) -> Option<usize> {
        Some(self.request.decisions)
    }
    fn fixture_asset(&self, seed: u64) -> Result<Option<alife_core::FoundationWeightAsset>> {
        Ok(Some(crate::initial_n2048_care_asset(seed)?))
    }
    fn admit(
        &mut self,
        cfg: &CpuContinuationConfig,
        _source: Option<&Value>,
        _hashes: &BTreeMap<String, String>,
    ) -> Result<Value> {
        let req = &self.request;
        if cfg.fixture {
            return Ok(json!({"allocation":"development-fixture-only","historical_freshness":"unknown"}));
        }
        if self.s.assessment {
            let prev = cfg.previous.as_deref().ok_or("source missing")?;
            let hist = req.seed_history.as_deref().ok_or("history missing")?;
            let p = crate::foundation_training_cycle::admit_native_cpu_care_assessment_seed(
                prev,
                hist,
                &cfg.output,
                cfg.seed,
                req.known_exclusions,
            )?;
            return Ok(json!({"allocation":"assessment-no-training",
                "seed_admission":p["seed_admission"],"source_sha256":p["source_sha256"]}));
        }
        let r = match &self.s.collection_binding {
            Some((a, p)) => admission::CareSeedReservation::reserve_collection(cfg, req, a, *p)?,
            None => admission::CareSeedReservation::reserve(cfg, req)?,
        };
        let prov = r.provenance["seed_admission"].clone();
        self.s.reservation = Some(r);
        Ok(prov)
    }
    fn validate_policy(&mut self, founder: &CpuFoundationTrainer) -> Result<()> {
        let (req, s) = (&self.request, &mut self.s);
        let grounded = founder.phenotype().sensor_profile().uses_terrain_vision_v1_layout();
        ok(grounded, "CPU care requires grounded natural-senses")?;
        s.prior = if s.assessment {
            None
        } else if s.explicit_deterministic_prior {
            Some(RuntimeSemanticPrior::deterministic_for_training(req.seed))
        } else {
            RuntimeSemanticPrior::from_environment(req.seed, true)?
        };
        if is_rich_lesson(req.lesson) {
            if let Some(p) = s.prior.as_mut() {
                p.require_rich_information();
            }
        }
        Ok(())
    }
    fn prepare_world(&mut self, world: &mut alife_world::HeadlessWorld) -> Result<()> {
        let (req, s) = (&self.request, &mut self.s);
        let food_pos = if let Some(layout) = &req.layout {
            Some(layout.prepare(world)?)
        } else if let Some([x, z]) = req.food_offset {
            crate::foundation_training::ground_foundation_training_world(world)?;
            let o = entity_pos(world, founder_entity(world)?.1)?;
            Some([o.x + x, o.z + z])
        } else {
            None
        };
        let mut sc = configure_foundation_scenario_with_food_need(
            world,
            req.seed,
            Some(req.lesson),
            food_pos,
            true,
            req.food_need_condition,
        )?;
        if s.assessment {
            evaluation::ensure_no_teacher(world)?;
            sc.silent_request = true;
            sc.teacher_cue_tokens.clear();
        }
        let (learner, body) = founder_entity(world)?;
        if req.lesson == FoundationTeacherLesson::RelocatedFood {
            let (o, st) = (entity_pos(world, body)?, entity_pos(world, sc.food)?);
            let k = [-1.0, 1.0][usize::from(req.seed & 1 == 0)];
            s.relocation_target = Some(Vec3f::new(o.x - k * (st.z - o.z), st.y, o.z + k * (st.x - o.x)));
        }
        s.summary = Some(FoundationFoodOutcome::new(learner, sc.food));
        s.scenario = Some(sc);
        Ok(())
    }
    fn before_step(&mut self, host: &mut CpuCanonicalHost, founder: &CpuFoundationTrainer) -> Result<()> {
        let (req, s) = (&self.request, &mut self.s);
        let sc = s.scenario.as_ref().ok_or("care scene missing")?;
        close_foundation_navigation_gate_in_world(host.world_mut(), sc)?;
        let elapsed = host.world().tick().raw().saturating_sub(sc.start_tick);
        if let Some(pos) = s.relocation_target.filter(|_| s.relocation_row.is_none() && elapsed >= 2) {
            if relocate_unheld_foundation_food(host.world_mut(), sc.food, pos)? {
                s.relocation_row = Some(s.traces.len());
            }
        }
        if s.assessment {
            evaluation::ensure_no_teacher(host.world())?;
        } else {
            expose_foundation_teacher_cue(host.world_mut(), sc)?;
        }
        if is_rich_lesson(req.lesson) {
            if let Some(p) = s.prior.as_mut() {
                for (draft, seq) in host.semantic_prior_inputs(founder)? {
                    p.prime_with_receipt(draft, seq)?;
                }
            }
        }
        s.ownership_before = ownership(host.world(), sc.food);
        Ok(())
    }
    fn prepare_draft(
        &mut self,
        draft: PerceptionFrameDraft,
        sequence: ExperienceSequenceId,
    ) -> std::result::Result<PerceptionFrameDraft, ScaffoldContractError> {
        match self.s.prior.as_mut() {
            Some(prior) => prior.prepare(draft, sequence),
            None => Ok(draft),
        }
    }
    fn after_step(
        &mut self,
        host: &CpuCanonicalHost,
        founder: &CpuFoundationTrainer,
        step: &CpuCanonicalStep,
    ) -> Result<()> {
        let (req, s) = (&self.request, &mut self.s);
        if s.assessment {
            evaluation::ensure_no_teacher(host.world())?;
        }
        let sc = s.scenario.as_ref().ok_or("care scene missing")?;
        let sum = s.summary.as_mut().ok_or("care outcome missing")?;
        for row in &step.decisions {
            row.patch.validate_contract()?;
            let (dec, outc) = (row.patch.decision(), row.patch.outcome());
            let frame = row.patch.pre_action().perception();
            let heard_t = s.assessment && evaluation::teacher_heard(frame);
            ok(!heard_t, "assessment heard a teacher")?;
            let ev = dec.neural_evidence()?;
            let id_ok = row.organism_id == sum.organism
                && frame.organism_id() == row.organism_id
                && dec.policy_backend() == alife_core::PolicyBackend::NeuralClosedLoopCpu
                && ev.frame_digest == frame.frame_digest();
            ok(id_ok, "inconsistent CPU learner identity")?;
            if let Some(p) = s.prior.as_mut() {
                let seq = row.patch.header().sequence_id.raw();
                p.record_encoded_decision_input(frame, seq, ev.dispatch_generation, founder.phenotype());
            }
            s.cue_frames += usize::from(heard_foundation_teacher_cue(frame, &sc.teacher_cue_tokens));
            s.generic_consumed += usize::from(outcome_consumed(outc));
            let obs = FoodOutcomeObservation {
                organism: sum.organism,
                target: sum.target,
                decision_tick: step.tick_before,
                outcome_tick: step.tick_after,
                before: s.ownership_before,
                after: ownership(host.world(), sum.target),
            };
            let b = (sum.nourished_meal_events, sum.ordinary_acquisition_events, sum.consumption_events);
            sum.observe(obs, &row.patch);
            let (idx, meal) = (s.traces.len(), sum.nourished_meal_events > b.0);
            if meal {
                s.meal_rows.push(idx);
            }
            let mut tr = json!({"row":idx,"organism":row.organism_id,"sequence":row.patch.header().sequence_id,
                "decision_tick":step.tick_before,"outcome_tick":step.tick_after,
                "frame_digest":frame.frame_digest(),"dispatch_generation":ev.dispatch_generation,
                "action":dec.selected_action,"bundle":row.patch.selected_bundle(),
                "outcome":outc,"ppo_action":row.action,"nourished_meal":meal});
            if s.assessment {
                tr["acquisition_event"] = json!(sum.ordinary_acquisition_events > b.1);
                tr["consumption_event"] = json!(sum.consumption_events > b.2);
            }
            match req.lesson {
                FoundationTeacherLesson::RelocatedFood => {
                    tr["food_relocated"] = json!(s.relocation_row.is_some());
                    tr["food_position"] = json!(host.world().entity(sum.target).map(|f| f.position));
                }
                FoundationTeacherLesson::ObstacleNavigation => {
                    let vis = frame.candidates().iter().any(|c| c.target.entity == Some(sum.target));
                    let (blk, mov) = (teacher_outcome_blocked(outc), teacher_outcome_moved(outc));
                    s.navigation_rows.push((vis, blk, mov));
                    tr["food_visible"] = json!(vis);
                    tr["navigation_blocked"] = json!(blk);
                    tr["navigation_moved"] = json!(mov);
                }
                _ => {}
            }
            if let Some((gate, pos)) = sc.closing_gate {
                let closed = host.world().entity(gate).is_some_and(|o| o.position == pos);
                tr["navigation_gate_closed"] = json!(closed);
            }
            obs.decorate_trace(&mut tr);
            s.traces.push(tr);
        }
        Ok(())
    }
    fn finish_collection(
        &mut self,
        host: &CpuCanonicalHost,
        _founder: &CpuFoundationTrainer,
        rows: &BTreeMap<u64, Vec<CpuCollectedDecision>>,
        train_rows: usize,
        out: &Path,
    ) -> Result<CpuEpisodeReceipt> {
        let (policy_sha, lives) = self.private_life_archive(host, out)?;
        let (req, s) = (&self.request, &mut self.s);
        let sc = s.scenario.as_ref().ok_or("care setup missing")?;
        let sum = s.summary.as_ref().ok_or("care outcome missing")?;
        let meals = s.meal_rows.iter().filter(|i| **i < train_rows).count();
        for (i, t) in s.traces.iter_mut().enumerate() {
            Self::tag_row(t, i, train_rows, s.assessment);
        }
        let write = |n: &str, v: &Value, atomic: bool| -> Result<()> {
            if atomic {
                admission::write_atomic(&out.join(n), v)
            } else {
                Ok(fs::write(out.join(n), serde_json::to_vec(v)?)?)
            }
        };
        if req.record_diagnostic_replay {
            let r = json!({"schema":1,"backend":"native-cpu","collection_policy_sha256":policy_sha,"rows":rows});
            write("care-replay.json", &r, false)?;
        }
        let trace = json!({"schema":1,"backend":"native-cpu","lesson":req.lesson,"rows":s.traces});
        write("care-trace.json", &trace, s.assessment)?;
        write("care-prior-lives.json", &lives, true)?;
        if let Some(r) = s.reservation.as_ref() {
            write("care-seed-admission.json", &r.provenance, false)?;
        }
        let pm = s.prior.as_ref().map(|p| &p.metrics);
        write_foundation_lesson_prior_readiness(pm, out, Some(req.lesson))?;
        let meal_done = trained_care_meal_completed(sum, train_rows, &s.meal_rows);
        let done = match req.lesson {
            FoundationTeacherLesson::ObstacleNavigation => {
                grounded_navigation_completed(meal_done, s.navigation_rows.iter().take(train_rows).copied())
            }
            FoundationTeacherLesson::RelocatedFood => {
                meal_done
                    && s.relocation_row.is_some_and(|rel| s.meal_rows.iter().any(|r| *r >= rel && *r < train_rows))
            }
            _ => meal_done,
        };
        let mut metadata = json!({"schema":1,"kind":"care-first-cpu-episode","lesson":req.lesson,
            "episode_body":"new-prepared-cohort","persistent_learning":"native-founder-and-full-actor-value-optimizer",
            "raw_replay_recorded":req.record_diagnostic_replay,
            "setup_ticks_are_training_rows":false,"setup_tick":sc.start_tick,
            "food_need_initialization":sc.food_need_initialization,"navigation_gate":sc.closing_gate,
            "food_relocation_target":s.relocation_target,"food_relocation_row":s.relocation_row,
            "held_food_setup":sc.held_food_setup,"reachable_food_setup":sc.reachable_food_setup,
            "teacher_cue_tokens":sc.teacher_cue_tokens,"teacher_cue_frames":s.cue_frames,
            "food_outcome":sum,"generic_consumed_events":s.generic_consumed,
            "captured_nourished_meals":sum.nourished_meal_events,"trained_nourished_meals":meals,
            "bootstrap_nourished_meals":sum.nourished_meal_events-meals,"lesson_completed":done,
            "curriculum_progression":"none; explicit supported care schedule only",
            "semantic_prior":pm,"prior_failure_policy":"log_and_continue_without_prior",
            "critic_optimizer":PpoConfig::default().value_optimizer});
        if let Some(l) = &req.layout {
            metadata["layout"] = json!(l);
        }
        if let Some(o) = req.food_offset {
            metadata["food_offset"] = json!(o);
        }
        if let Some((_, plan)) = &s.collection_binding {
            metadata["care_round_plan_sha256"] = json!(plan);
            metadata["comparison_role"] = json!("serial-collection-parity-control");
        }
        if s.assessment {
            let cnt = |k: &str| s.traces.iter().take(train_rows).filter(|r| r[k] == true).count();
            let assess = json!({"kind":"care-cpu-assessment","teacher_present":false,"teacher_cue_frames":0,
                "semantic_prior_enabled":false,"prior_failure_policy":"disabled-independent-of-environment",
                "evaluated_decisions":train_rows,"evaluated_nourished_meals":meals,
                "evaluated_ordinary_acquisitions":cnt("acquisition_event"),"evaluated_consumptions":cnt("consumption_event"),
                "trained_nourished_meals":0,"offline_actor_optimizer_updates":0,"offline_value_optimizer_updates":0,
                "persistent_learning":"fresh-private-life-with-ordinary-biology-waking-learning-and-sleep; frozen-founder-and-full-optimizers"});
            merge_json(&mut metadata, assess);
        }
        add_unknown_freshness_context(&mut metadata, req.known_exclusions);
        write("care-episode.json", &metadata, false)?;
        let mut artifacts: Vec<String> = CARE_BASE_ARTIFACTS.split(' ').map(str::to_owned).collect();
        artifacts.insert(3, private_name(out)?);
        let has_ready = out.join("semantic-prior-readiness.json").is_file();
        for (on, name) in [
            (req.record_diagnostic_replay, "care-replay.json"),
            (s.reservation.is_some(), "care-seed-admission.json"),
            (has_ready, "semantic-prior-readiness.json"),
        ] {
            if on {
                artifacts.push(name.into());
            }
        }
        Ok(CpuEpisodeReceipt { metadata, artifacts })
    }
}
