//! Dedicated CPU lane: exact history, durable exclusions and terminal attempts.
use super::*;
use crate::foundation_training_cycle::{
    admit_native_cpu_care_collection_seed, admit_native_cpu_care_seed, read_native_cpu_care_evidence as read_raw_ev,
};
use alife_training::native_receipt::sha256_file;
use alife_training::{FoundationTrainerCheckpoint, FoundationTrainingBackendV1, PpoValueHeadCheckpoint};
use std::{collections::BTreeSet, io::Write, path::Component};

pub(super) const LEDGER: &str = ".grab-food-seed-reservations.json";
const LOCK: &str = ".eat-held-food-owner.lock";
const NATIVE_SCALARS: &str = "policy_version seed founder_seed_base biological_objective_version critic_objective_version objective_state_reset mode backend receipt_filename handoff_filename";

pub(super) fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let now = std::time::SystemTime::now();
    let ns = now.duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let tmp = path.with_extension(format!("{}-{ns}.pending", std::process::id()));
    let mut f = fs::OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let res = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        #[cfg(unix)]
        fs::File::open(path.parent().ok_or("no parent")?)?.sync_all()?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(tmp);
    }
    res
}
pub(super) fn write_atomic(path: &Path, value: &Value) -> Result<()> {
    write_atomic_bytes(path, &serde_json::to_vec_pretty(value)?)
}
struct LaneLock(PathBuf, Option<fs::File>);
impl Drop for LaneLock {
    fn drop(&mut self) {
        drop(self.1.take());
        let _ = fs::remove_file(&self.0);
    }
}
fn lock_lane(lane: &Path) -> Result<LaneLock> {
    let path = lane.join(LOCK);
    let mut f = fs::OpenOptions::new().create_new(true).write(true).open(&path)?;
    writeln!(f, "pid={}", std::process::id())?;
    f.sync_all()?;
    Ok(LaneLock(path, Some(f)))
}
fn has_seal(out: &Path, name: &str) -> Result<bool> {
    match fs::symlink_metadata(out.join(name)) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}
fn valid_sha(v: &Value) -> bool {
    v.as_str().is_some_and(hex64)
}
fn pending_match(att: &Value, seed: u64, out: &Path) -> bool {
    att["status"] == "pending" && att["seed"].as_u64() == Some(seed) && att["output"] == json!(out)
}
fn last_att(ledger: &Value) -> Result<&Value> {
    j_arr(ledger, "cpu_care_attempts")?.last().ok_or_else(|| "attempt missing".into())
}
fn last_att_mut(ledger: &mut Value) -> Result<&mut Value> {
    let a = ledger["cpu_care_attempts"].as_array_mut();
    a.and_then(|v| v.last_mut()).ok_or_else(|| "attempt missing".into())
}

fn read_ledger(path: &Path) -> Result<Value> {
    let is_sym = fs::symlink_metadata(path)?.file_type().is_symlink();
    ok(!is_sym, "CPU care ledger must not be a symlink")?;
    let ledger = read_ev(path)?;
    let hdr = ledger["kind"] == "grab-food-seed-ledger" && ledger["cpu_care_schema"] == 1;
    ok(hdr, "wrong ledger owner; use a dedicated lane")?;
    let atts = j_arr(&ledger, "cpu_care_attempts")?;
    let ranges = ledger["training_seed_ranges"].as_array();
    let (mut seeds, mut outs, mut latest) = (BTreeSet::new(), BTreeSet::new(), None);
    for (i, att) in atts.iter().enumerate() {
        let (seed, out, st) = (j_u64(att, "seed")?, j_str(att, "output")?, j_str(att, "status")?);
        let good = seed > 0
            && seeds.insert(seed)
            && outs.insert(out)
            && Path::new(out).is_absolute()
            && matches!(st, "pending" | "accepted" | "failed" | "collected")
            && (st != "pending" || i + 1 == atts.len())
            && latest.is_none_or(|p| p == &att["source_sha256"])
            && ranges.is_some_and(|r| r.iter().any(|e| e == &json!([seed, seed])));
        ok(good, "CPU attempt lineage/status/exclusion changed")?;
        if att.get("collection").is_some() {
            collection_binding(att)?;
            ok(st != "accepted", "collection cannot accept founder")?;
        } else {
            ok(st != "collected", "collected attempt lacks plan")?;
        }
        let pin = st != "collected" || valid_sha(&att["result"]["collector_commit_sha256"]);
        ok(pin, "collected attempt lacks commit pin")?;
        latest = Some(if st == "accepted" { &att["native_output_sha256"] } else { &att["source_sha256"] });
        let has4 = latest.is_some_and(|p| p.as_object().is_some_and(|m| m.len() == 4));
        ok(has4, "CPU attempt lacks exact native source pins")?;
    }
    Ok(ledger)
}

pub(super) struct CareSeedReservation {
    pub provenance: Value,
    ledger_path: PathBuf,
    output: PathBuf,
    seed: u64,
    _lock: LaneLock,
}
impl CareSeedReservation {
    pub fn reserve_collection(
        cfg: &CpuContinuationConfig,
        req: &CpuCareRequest,
        assignment: &CpuCollectorAssignmentV1,
        plan_sha256: [u8; 32],
    ) -> Result<Self> {
        let matches = !cfg.fixture
            && !req.fixture
            && cfg.seed == req.seed
            && cfg.ticks == req.decisions.checked_add(1).ok_or("dose overflow")?
            && cfg.temperature.to_bits() == req.temperature.to_bits();
        ok(matches, "collection reservation differs from request")?;
        let binding = json!({"assignment":assignment,"plan_sha256":plan_sha256,
            "temperature":cfg.temperature,"provenance_sha256":"0".repeat(64)});
        collection_binding(&json!({"seed":cfg.seed,"lesson":req.lesson,
            "decisions":req.decisions,"collection":binding}))?;
        let res = Self::reserve_inner(cfg, req, true)?;
        let mut ledger = read_ledger(&res.ledger_path)?;
        let att = last_att_mut(&mut ledger)?;
        ok(pending_match(att, cfg.seed, &cfg.output), "attempt changed")?;
        att["collection"] = binding;
        att["collection"]["provenance_sha256"] = json!(sha_val(&res.provenance)?);
        write_atomic(&res.ledger_path, &ledger)?;
        Ok(res)
    }
    pub fn reserve(cfg: &CpuContinuationConfig, req: &CpuCareRequest) -> Result<Self> {
        Self::reserve_inner(cfg, req, false)
    }
    fn reserve_inner(cfg: &CpuContinuationConfig, req: &CpuCareRequest, col: bool) -> Result<Self> {
        let prev = cfg.previous.as_deref().ok_or("care source missing")?;
        let hist = req.seed_history.as_deref().ok_or("seed history missing")?;
        let lane = cfg.output.parent().ok_or("care output has no lane")?;
        let mixed = lane.join(".mixed-care-seed-reservations.json").exists();
        ok(!mixed, "CPU care requires a dedicated CPU lane")?;
        let admit = if col { admit_native_cpu_care_collection_seed } else { admit_native_cpu_care_seed };
        let admitted = admit(prev, hist, &cfg.output, cfg.seed, req.known_exclusions)?;
        fs::create_dir_all(lane)?;
        let lock = lock_lane(lane)?;
        let prov = admit(prev, hist, &cfg.output, cfg.seed, req.known_exclusions)?;
        ok(prov == admitted, "source/history changed before reserve")?;
        let ledger_path = lane.join(LEDGER);
        let mut ledger = if ledger_path.exists() {
            read_ledger(&ledger_path)?
        } else {
            json!({"schema":1,"kind":"grab-food-seed-ledger","cpu_care_schema":1,
                "training_seed_ranges":[],"assessment_seeds":[],"allocations":[],"cpu_care_attempts":[]})
        };
        let atts = j_arr(&ledger, "cpu_care_attempts")?;
        let no_pend = !atts.iter().any(|a| a["status"] == "pending");
        ok(no_pend, "pending attempt exists; reconcile first")?;
        let dup = atts.iter().any(|a| a["seed"].as_u64() == Some(cfg.seed) || a["output"] == json!(cfg.output));
        ok(!dup, "care seed/output already attempted; no retries")?;
        let exp = atts
            .iter()
            .rev()
            .find(|a| a["status"] == "accepted")
            .map(|a| &a["native_output_sha256"])
            .or_else(|| atts.first().map(|a| &a["source_sha256"]));
        let cont = exp.is_none_or(|p| *p == prov["source_sha256"]);
        ok(cont, "must continue latest accepted founder")?;
        let r_arr = ledger["training_seed_ranges"].as_array_mut().ok_or("bad ranges")?;
        r_arr.push(json!([cfg.seed, cfg.seed]));
        let a_arr = ledger["cpu_care_attempts"].as_array_mut().ok_or("bad attempts")?;
        a_arr.push(json!({"status":"pending","seed":cfg.seed,"output":cfg.output,
            "source":prev,"source_sha256":prov["source_sha256"],
            "source_policy_version":prov["native_source_receipt"]["policy_version"],
            "lesson":req.lesson,"decisions":req.decisions,"food_need_condition":req.food_need_condition,
            "food_offset":req.food_offset,"layout":req.layout,"seed_admission":prov["seed_admission"]}));
        write_atomic(&ledger_path, &ledger)?;
        Ok(Self { provenance: prov, ledger_path, output: cfg.output.clone(), seed: cfg.seed, _lock: lock })
    }
    fn update(&self, status: &str, receipt: Value) -> Result<()> {
        let mut ledger = read_ledger(&self.ledger_path)?;
        let att = last_att_mut(&mut ledger)?;
        ok(pending_match(att, self.seed, &self.output), "attempt changed")?;
        att["status"] = json!(status);
        att["result"] = receipt.clone();
        if status == "accepted" {
            att["native_output_sha256"] = receipt["native_source_sha256"].clone();
        }
        write_atomic(&self.ledger_path, &ledger)
    }
    pub fn accept(&mut self, receipt: &Value) -> Result<()> {
        validate_care_output(&self.output, receipt)?;
        let ledger = read_ledger(&self.ledger_path)?;
        let att = last_att(&ledger)?;
        ok(att.get("collection").is_none(), "collection cannot accept")?;
        validate_attempt_output(att, receipt)?;
        let pins = SOURCE_CORE_FILES
            .split(' ')
            .map(|n| Ok((n.to_owned(), json!(sha_at(&self.output, n)?))))
            .collect::<Result<Map<_, _>>>()?;
        let res = json!({"native_source_sha256":pins,"policy_version":receipt["policy_version"],
            "actor_optimizer_step":receipt["actor_optimizer_step"],
            "value_optimizer_step":receipt["value_optimizer_step"]});
        self.update("accepted", res)
    }
    pub fn fail(&mut self, reason: &str) -> Result<()> {
        let sealed = has_seal(&self.output, "cpu-cycle.json")? || has_seal(&self.output, CPU_COLLECTOR_COMMIT_FILE)?;
        ok(!sealed, "output acquired seal despite failure")?;
        self.update("failed", json!({"error":reason,"seed_consumed":true}))
    }
    pub fn collected(&mut self) -> Result<Value> {
        let ledger = read_ledger(&self.ledger_path)?;
        let att = last_att(&ledger)?;
        ok(pending_match(att, self.seed, &self.output), "collection changed")?;
        let receipt = validate_collection_output(att, &self.output)?;
        self.update("collected", receipt.clone())?;
        Ok(receipt)
    }
}

fn collection_binding(att: &Value) -> Result<(CpuCollectorAssignmentV1, [u8; 32], f32)> {
    let b = att.get("collection").ok_or("attempt not collection-bound")?;
    let (a, plan): (CpuCollectorAssignmentV1, [u8; 32]) = (j_as(&b["assignment"])?, j_as(&b["plan_sha256"])?);
    let temp = b["temperature"].as_f64().ok_or("missing temp")? as f32;
    let (seed, dose) = (j_u64(att, "seed")?, j_u64(att, "decisions")?);
    let txt = |s: &str| !s.trim().is_empty() && s.len() <= 256;
    let valid = (1..=128).contains(&dose)
        && plan != [0; 32]
        && temp.is_finite()
        && temp > 0.
        && valid_sha(&b["provenance_sha256"])
        && txt(&a.collector_run_id)
        && txt(&a.producer_revision)
        && txt(&a.lesson)
        && a.backend == FoundationTrainingBackendV1::NativeCpu
        && seed != 0
        && a.world_seed == seed
        && a.sampling_seed == (seed as u32) ^ ((seed >> 32) as u32)
        && a.sampling_counter_start == 0
        && u64::from(a.sampling_counter_end) == dose + 1
        && a.episode_config_sha256 != [0; 32]
        && att["lesson"] == a.lesson;
    ok(valid, "collection binding differs from reserved episode")?;
    Ok((a, plan, temp))
}

struct FrozenState {
    actor: FoundationTrainerCheckpoint,
    value: PpoValueHeadCheckpoint,
    inputs: alife_core::PhenotypeCompilerInputs,
    policy_bytes: Vec<u8>,
    founder: CpuFoundationTrainer,
}
fn load_and_restore(
    out: &Path,
    check_cp: impl FnOnce(&CpuCanonicalCheckpoint) -> Result<()>,
) -> Result<(FrozenState, CpuCanonicalHost)> {
    let actor: FoundationTrainerCheckpoint = json_at(out, "collection-actor-checkpoint.json")?;
    let value: PpoValueHeadCheckpoint = json_at(out, "initial-value-checkpoint.json")?;
    let inputs: alife_core::PhenotypeCompilerInputs = json_at(out, "collection-compiler-inputs.json")?;
    let cap = alife_core::BrainCapacityClass::n2048();
    let phen = alife_core::PhenotypeCompiler::compile_validated(&inputs, &cap)?;
    let policy_bytes = fs::read(out.join("collection-policy.alife-foundation"))?;
    let asset = alife_core::FoundationWeightAsset::decode_canonical(&policy_bytes)?;
    ok(inputs.n2048_candidate_asset() == Some(&asset), "compiler asset differs")?;
    let founder = CpuFoundationTrainer::from_checkpoint(phen, asset, actor.clone())?;
    let cp = read_cpu_private_checkpoint(out)?;
    check_cp(&cp)?;
    let host = CpuCanonicalHost::from_checkpoint(cp, &founder)?;
    Ok((FrozenState { actor, value, inputs, policy_bytes, founder }, host))
}
fn check_source_frozen(src: &Path, f: &FrozenState, exact_json: bool) -> Result<()> {
    let actor: FoundationTrainerCheckpoint = json_at(src, "actor-checkpoint.json")?;
    let value: PpoValueHeadCheckpoint = json_at(src, "value-checkpoint.json")?;
    let same = if exact_json {
        serde_json::to_vec(&f.actor)? == serde_json::to_vec(&actor)?
            && serde_json::to_vec(&f.value)? == serde_json::to_vec(&value)?
    } else {
        actor == f.actor && value == f.value
    };
    let same_pol = f.policy_bytes == fs::read(src.join("trained.alife-foundation"))?;
    ok(same && same_pol, "frozen founder or optimizer changed")
}
fn check_prov(prov: &Value, src: &Value, adm: &Value, seed: &Value) -> Result<()> {
    let same = prov["source_sha256"] == *src && prov["seed_admission"] == *adm && prov["world_seed"] == *seed;
    ok(same, "care admission provenance differs")
}
fn check_replay(out: &Path, ep: &Value, arts: Option<&Map<String, Value>>) -> Result<()> {
    let rec = match ep.get("raw_replay_recorded") {
        Some(Value::Bool(v)) => *v,
        None if arts.is_some() => true,
        _ => return Err("invalid raw replay recording metadata".into()),
    };
    let art_ok = arts.is_none_or(|a| a.contains_key("care-replay.json") == rec);
    ok(art_ok && rec == out.join("care-replay.json").is_file(), "replay mismatch")
}
fn verify_pin_map(dir: &Path, pins: &Map<String, Value>, allow_coop: bool) -> Result<()> {
    let base = if allow_coop && !pins.is_empty() { Some(dir.canonicalize()?) } else { None };
    for (name, exp) in pins {
        let key = Path::new(name);
        let ok_key = (key.components().count() == 1
            || (allow_coop && name == "cooperative-result/cooperative-round.json"))
            && key.components().all(|c| matches!(c, Component::Normal(_)));
        ok(ok_key, "noncanonical pinned path")?;
        let mut p = dir.to_path_buf();
        for c in key.components() {
            p.push(c.as_os_str());
            if allow_coop {
                ok(!fs::symlink_metadata(&p)?.file_type().is_symlink(), "pinned symlink")?;
            }
        }
        if let Some(ref b) = base {
            ok(p.canonicalize()?.starts_with(b), "pinned path escaped")?;
        }
        ok(exp.as_str() == Some(sha256_file(p)?.as_str()), "pinned bytes changed")?;
    }
    Ok(())
}

fn validate_collection_output(att: &Value, out: &Path) -> Result<Value> {
    let (a, plan, temp) = collection_binding(att)?;
    ok(!has_seal(out, "cpu-cycle.json")?, "mixed receipt domains")?;
    let shard = read_cpu_collector_output(out)?;
    let (commit_bytes, _) = read_raw_ev(&out.join(CPU_COLLECTOR_COMMIT_FILE))?;
    let (md, ep) = (ev_at(out, "collection-metadata.json")?, ev_at(out, "care-episode.json")?);
    let (prov_bytes, prov) = read_raw_ev(&out.join("care-seed-admission.json"))?;
    validate_food_need_condition(att, &ep)?;
    validate_food_offset_binding(att, &ep)?;
    let src_v = j_u64(att, "source_policy_version")?;
    let ver = src_v.checked_add(1).ok_or("policy version overflow")?;
    let dose = j_u64(att, "decisions")? as usize;
    let md_exp = json!({"schema_version":1,"mode":"native_cpu_collect_only","backend":"native-cpu",
        "source_policy_version":src_v,"collection_policy_version":ver,
        "offline_actor_optimizer_updates":0,"offline_value_optimizer_updates":0,
        "world_seed":a.world_seed,"seed_admission":att["seed_admission"],"episode":ep});
    let bound = shard.assignment == a
        && shard.trajectories.len() == 1
        && json_eq(&md, md_exp)
        && ep["kind"] == "care-first-cpu-episode"
        && ep["lesson"] == att["lesson"]
        && json!(sha(&prov_bytes)) == att["collection"]["provenance_sha256"];
    ok(bound, "collection differs from bound reservation")?;
    check_prov(&prov, &att["source_sha256"], &att["seed_admission"], &json!(a.world_seed))?;
    let traj = &shard.trajectories[0];
    let alive = traj.final_record.lifecycle().is_alive() && traj.decisions.len() == dose + 1;
    ok(alive, "collection requires complete dose and living bootstrap")?;
    check_replay(out, &ep, None)?;
    let tr = ev_at(out, "care-trace.json")?;
    let rows = j_arr(&tr, "rows")?;
    let tr_ok = tr["backend"] == "native-cpu"
        && tr["lesson"] == att["lesson"]
        && rows.len() == dose + 1
        && rows.iter().enumerate().all(|(i, r)| r["loss_row"] == (i < dose));
    ok(tr_ok, "care trace breaks reserved loss/bootstrap boundary")?;
    let src = out.join("source-native");
    let pins = j_obj(att, "source_sha256")?;
    ok(pins.len() == 4, "collection predecessor pins missing")?;
    let rnames: Vec<_> =
        ["cpu-cycle.json", "cycle.json", "group50.json"].into_iter().filter(|n| pins.contains_key(*n)).collect();
    let [rname] = rnames.as_slice() else {
        return Err("collection predecessor receipt domain ambiguous".into());
    };
    for name in [*rname, "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"] {
        let exp = pins.get(name).filter(|v| valid_sha(v)).ok_or("predecessor pin missing")?;
        ok(json!(sha_at(&src, name)?) == *exp, "predecessor changed")?;
    }
    crate::validate_foundation_training_group_source(&src)?;
    let (native, rnat) = (ev_at(&src, rname)?, &prov["native_source_receipt"]);
    let nat_ok = native["policy_version"] == src_v && NATIVE_SCALARS.split(' ').all(|f| native[f] == rnat[f]);
    ok(nat_ok, "source receipt differs from reservation provenance")?;
    let (f, host) = load_and_restore(out, |cp| {
        let cp_ok = cp.sampling_seed == a.sampling_seed
            && cp.sampling_counter == a.sampling_counter_end
            && cp.world.config.deterministic_seed == a.world_seed;
        ok(cp_ok, "private host sampling provenance differs")
    })?;
    check_source_frozen(&src, &f, true)?;
    let (val, cfg) = (CpuValueHead::from_checkpoint(f.value.clone())?, ppo_cfg(temp));
    let snap = CpuCollectionSnapshotV1::capture(&f.founder, &val, &f.inputs, cfg, ver)?;
    ok(snap == shard.snapshot, "collection snapshot mismatch")?;
    let org_id = traj.final_record.organism_id();
    let rec_org = host.world().organism_registry().get(org_id).ok_or("host lost org")?;
    let same_org = serde_json::to_vec(rec_org)? == serde_json::to_vec(&traj.final_record)?;
    ok(same_org, "trajectory and private host state differ")?;
    let lives = ev_at(out, "care-prior-lives.json")?;
    let lives_ok =
        lives["collection_policy_sha256"] == sha(&f.policy_bytes) && lives["world_tick"] == json!(host.world().tick());
    ok(lives_ok, "prior archive differs from frozen host")?;
    let payload_sha = shard.payload_sha256;
    let cohort =
        admit_cpu_collector_shards(&f.founder, &val, &f.inputs, cfg, ver, std::slice::from_ref(&a), vec![shard], 1, 0)?;
    let admitted_rows: usize = cohort.windows().iter().map(|w| w.actor.batch.len()).sum();
    ok(admitted_rows == dose, "admitted loss rows differ from dose")?;
    let same_commit = fs::read(out.join(CPU_COLLECTOR_COMMIT_FILE))? == commit_bytes;
    ok(same_commit, "collector commit changed during validation")?;
    Ok(json!({"collector_commit_sha256":sha(&commit_bytes),"shard_payload_sha256":payload_sha,
        "plan_sha256":plan,"source_sha256":att["source_sha256"],"source_policy_version":src_v,
        "collection_policy_version":ver,"seed":a.world_seed,"lesson":a.lesson,
        "training_rows":dose,"captured_rows":dose+1,"bootstrap_rows":1,
        "offline_actor_optimizer_updates":0,"offline_value_optimizer_updates":0,
        "actor_optimizer_step":f.actor.optimizer_step,"value_optimizer_step":f.value.optimizer_step}))
}

/// Read-only reuse of the consumed reservation; this does not seed-admit again.
pub(super) fn validate_collected_attempt(
    lane: &Path,
    out: &Path,
    assignment: &CpuCollectorAssignmentV1,
    plan_sha256: [u8; 32],
) -> Result<Value> {
    let lane = lane.canonicalize()?;
    ok(!out.is_symlink(), "collected output is a symlink")?;
    let out = out.canonicalize()?;
    ok(out.parent() == Some(lane.as_path()), "output escaped lane")?;
    let atts = collection_attempts(&lane)?;
    let att = atts
        .iter()
        .find(|a| a["output"] == json!(out) && a["status"] == "collected")
        .ok_or("no terminal collected reservation for CPU output")?;
    let (ba, bp, _) = collection_binding(att)?;
    ok(&ba == assignment && bp == plan_sha256, "reservation mismatch")?;
    let receipt = validate_collection_output(att, &out)?;
    ok(receipt == att["result"], "receipt differs from reservation")?;
    Ok(receipt)
}

pub(super) fn collection_attempts(lane: &Path) -> Result<Vec<Value>> {
    if !has_seal(lane, LEDGER)? {
        return Ok(Vec::new());
    }
    Ok(j_arr(&read_ledger(&lane.join(LEDGER))?, "cpu_care_attempts")?.clone())
}

pub(super) fn validate_food_offset_binding(att: &Value, ep: &Value) -> Result<()> {
    let (req_l, act_l): (Option<CpuCareLayout>, Option<CpuCareLayout>) = (j_as(&att["layout"])?, j_as(&ep["layout"])?);
    ok(req_l == act_l, "CPU layout differs from reserved attempt")?;
    let (req_o, act_o): (Option<[f32; 2]>, Option<[f32; 2]>) = (j_as(&att["food_offset"])?, j_as(&ep["food_offset"])?);
    ok(req_o == act_o, "food offset differs from reserved attempt")?;
    if req_l.is_some() || req_o.is_some() {
        let lesson = j_as(&att["lesson"])?;
        if let Some(l) = req_l {
            l.validate(lesson, req_o)?;
        }
        if req_o.is_some() {
            validate_food_offset(lesson, req_o)?;
        }
    }
    Ok(())
}

pub(super) fn validate_food_need_condition(att: &Value, ep: &Value) -> Result<()> {
    let Some(cond) = att.get("food_need_condition") else {
        if let Some(init) = ep.get("food_need_initialization").filter(|v| !v.is_null()) {
            let act: FoundationFoodNeedCondition = j_as(&init["condition"])?;
            ok(act == FoundationFoodNeedCondition::NewbornV1, "legacy cannot age food need")?;
        }
        return Ok(());
    };
    let (cond, lesson): (FoundationFoodNeedCondition, FoundationTeacherLesson) = (j_as(cond)?, j_as(&att["lesson"])?);
    cond.validate_lesson(Some(lesson))?;
    let aged = matches!(lesson, FoundationTeacherLesson::Feeding | FoundationTeacherLesson::RelocatedFood);
    ok(!aged || ep["food_need_initialization"]["condition"] == json!(cond), "food need mismatch")
}

fn validate_attempt_output(att: &Value, receipt: &Value) -> Result<()> {
    validate_food_need_condition(att, &receipt["episode"])?;
    validate_food_offset_binding(att, &receipt["episode"])?;
    let matched = receipt["seed"] == att["seed"]
        && receipt["source_policy_version"] == att["source_policy_version"]
        && receipt["seed_provenance"]["source_sha256"] == att["source_sha256"]
        && receipt["episode"]["lesson"] == att["lesson"]
        && receipt["requested_training_ticks"] == att["decisions"]
        && receipt["seed_admission"] == att["seed_admission"];
    ok(matched, "sealed CPU output differs from reserved attempt")
}

/// No dispatch occurs here. An unsealed interrupted attempt is terminally failed;
/// a complete seal must pass exactly the same acceptance path as a normal run.
pub(super) fn reconcile(lane: &Path) -> Result<Value> {
    let lane = lane.canonicalize()?;
    let lock = lock_lane(&lane)?;
    let ledger_path = lane.join(LEDGER);
    let ledger = read_ledger(&ledger_path)?;
    let att = last_att(&ledger).ok().filter(|a| a["status"] == "pending").ok_or("no pending attempt")?;
    let output = PathBuf::from(j_str(att, "output")?);
    let in_lane = output.parent() == Some(lane.as_path()) && !output.is_symlink();
    ok(in_lane, "pending output escaped its dedicated lane")?;
    let mut r =
        CareSeedReservation { provenance: Value::Null, ledger_path, output, seed: j_u64(att, "seed")?, _lock: lock };
    let (tr, col) = (has_seal(&r.output, "cpu-cycle.json")?, has_seal(&r.output, CPU_COLLECTOR_COMMIT_FILE)?);
    ok(!(tr && col), "pending output mixes trained/collected")?;
    let mut out = json!({"output":r.output,"seed":r.seed,"dispatch":false});
    if col {
        out["status"] = json!("collected");
        out["result"] = r.collected()?;
    } else if tr {
        let receipt = ev_at(&r.output, "cpu-cycle.json")?;
        r.accept(&receipt)?;
        out["status"] = json!("accepted");
    } else {
        r.fail("interrupted unsealed episode reconciled; seed remains excluded")?;
        out["status"] = json!("failed");
    }
    Ok(out)
}

pub(super) fn validate_care_output(out: &Path, receipt: &Value) -> Result<()> {
    crate::validate_foundation_training_group_source(out)?;
    let actual = ev_at(out, "cpu-cycle.json")?;
    let n = j_u64(receipt, "requested_training_ticks")?;
    let next_v = receipt["source_policy_version"].as_u64().and_then(|p| p.checked_add(1));
    let seal_exp = json!({"complete":true,"backend":"native-cpu","objective_state_reset":false,
        "biological_objective_version":2,"critic_objective_version":1,"training_ticks":n,
        "trained_replay_rows":n,"captured_replay_rows":n+1,"bootstrap_replay_rows":1,
        "terminal_gpu_individual_restore_proven":false});
    let seal_ok = (1..=128).contains(&n)
        && actual == *receipt
        && json_eq(receipt, seal_exp)
        && receipt["policy_version"].as_u64() == next_v
        && receipt["episode"]["kind"] == "care-first-cpu-episode";
    ok(seal_ok, "care output seal or decision/bootstrap dose bad")?;
    let arts = j_obj(receipt, "episode_artifact_sha256")?;
    check_replay(out, &receipt["episode"], Some(arts))?;
    let has_priv = arts.contains_key(&private_name(out)?);
    ok(has_priv, "private recovery artifact missing from seal")?;
    let has_base = CARE_BASE_ARTIFACTS.split(' ').all(|n| arts.contains_key(n));
    ok(has_base, "required CPU care artifact missing")?;
    verify_pin_map(out, arts, false)?;
    ok(ev_at(out, "care-episode.json")? == receipt["episode"], "episode mismatch")?;
    let (f, _host) = load_and_restore(out, |_| Ok(()))?;
    let src = out.join("source-native");
    let src_pins = j_obj(receipt, "source_native_sha256")?;
    let anc_pins = j_obj(&receipt["seed_provenance"], "source_sha256")?;
    let anc_ok = anc_pins.iter().all(|(k, v)| src_pins.get(k) == Some(v));
    ok(anc_ok, "retained source pins differ from predecessor")?;
    verify_pin_map(&src, src_pins, true)?;
    let root_fix = receipt["source_policy_version"] == 0 && receipt["fixture"] == true && src_pins.is_empty();
    if !root_fix {
        ok(arts.contains_key("care-seed-admission.json"), "admission missing")?;
        let prov = ev_at(out, "care-seed-admission.json")?;
        check_prov(&prov, &receipt["seed_provenance"]["source_sha256"], &receipt["seed_admission"], &receipt["seed"])?;
        check_source_frozen(&src, &f, false)?;
    }
    for (init, fk, uk) in [
        (f.actor.optimizer_step, "actor_optimizer_step", "actor_optimizer_updates"),
        (f.value.optimizer_step, "value_optimizer_step", "value_optimizer_updates"),
    ] {
        let fin = receipt[fk].as_u64();
        let age_ok = receipt[uk].as_u64().is_some_and(|u| u > 0 && u64::from(init).checked_add(u) == fin);
        ok(age_ok, "optimizer age/update evidence disagrees")?;
    }
    Ok(())
}
