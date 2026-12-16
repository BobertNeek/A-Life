//! One retained world, one WAL-consumed session nonce, many PPO updates.
use super::*;
use alife_training::{CurrentTrainingCheckpointV1, SameIndividualCurrentV1, SameIndividualProgressV1};

const KIND: &str = "native-resident-continuous-run-v1";
const INIT: &[u8; 16] = b"ALIFE-CON-INI-1\n";
const WAL: &[u8; 16] = b"ALIFE-CON-WAL-1\n";
const FRONTIER: &[u8; 16] = b"ALIFE-CON-MAN-1\n";
const INTENT: &[u8; 16] = b"ALIFE-CON-REC-1\n";
const RETIRE: &[u8; 16] = b"ALIFE-CON-RET-1\n";
const OUTCOME: &[u8; 16] = b"ALIFE-CON-OUT-1\n";
#[path = "continuous_store/protocol.rs"]
mod protocol;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidentContinuousRequest {
    pub schema: u16,
    pub seed_range: [u64; 2],
    pub total_trained_decisions: usize,
    pub decisions_per_update: usize,
    pub snapshot_every_updates: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub care_assistance: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub cue_free_food_placement: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub preserve_disabled_prior_history: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub safe_food_imitation_coefficient: f32,
    pub sampling_temperature: f32,
    pub collection_cutoff_unix_seconds: u64,
    pub finalization_deadline_unix_seconds: u64,
    pub max_temporary_bytes: u64,
}
fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}

pub fn validate_resident_continuous_request(r: &ResidentContinuousRequest, now: u64) -> Result<()> {
    ensure(
        r.schema == 1
            && !(r.care_assistance && r.cue_free_food_placement)
            && r.seed_range[0] != 0
            && r.seed_range[0] <= r.seed_range[1]
            && (1..=10_000_000).contains(&r.total_trained_decisions)
            && (1..=36_000).contains(&r.decisions_per_update)
            && r.decisions_per_update <= r.total_trained_decisions
            && r.snapshot_every_updates != 0
            && r.safe_food_imitation_coefficient.is_finite()
            && (0.0..=1.0).contains(&r.safe_food_imitation_coefficient)
            && r.sampling_temperature.is_finite()
            && (0.0001..=128.).contains(&r.sampling_temperature)
            && r.collection_cutoff_unix_seconds > now
            && r.finalization_deadline_unix_seconds > r.collection_cutoff_unix_seconds
            && r.max_temporary_bytes > RECOVERY_HEADROOM + STARTUP_METADATA_HEADROOM,
        "invalid same-individual request/cadence/session/cutoff/budget",
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Owner {
    schema: u16,
    kind: String,
    store: PathBuf,
    pid: u32,
    baseline_sha256: String,
    request_sha256: String,
    request: ResidentContinuousRequest,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionWal {
    schema: u16,
    baseline_sha256: String,
    request_sha256: String,
    consumed: bool,
    seeds: CheckpointSeedsV1,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContinuousSnapshot {
    file: String,
    sha256: String,
    policy: u64,
    state: SameIndividualCurrentV1,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContinuousFrontier {
    schema: u16,
    baseline_sha256: String,
    request_sha256: String,
    snapshot: Option<ContinuousSnapshot>,
    previous_snapshot: Option<ContinuousSnapshot>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecoveryIntent {
    baseline_sha256: String,
    request_sha256: String,
    after_sha256: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    baseline_sha256: String,
    request_sha256: String,
    value: Value,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContinuousRetirement {
    schema: u16,
    kind: String,
    store: PathBuf,
    current_sha256: String,
    max_temporary_bytes: u64,
    files: BTreeMap<PathBuf, String>,
    directories: BTreeSet<PathBuf>,
}

fn persist_outcome(run: &Path, o: &Owner, name: &str, val: &Value) -> Result<()> {
    let out = Outcome {
        baseline_sha256: o.baseline_sha256.clone(),
        request_sha256: o.request_sha256.clone(),
        value: val.clone(),
    };
    let path = run.join(name);
    if path.exists() {
        let old: Outcome = read_metadata(&path, OUTCOME)?;
        return ensure(
            serde_json::to_vec(&old)? == serde_json::to_vec(&out)?,
            "continuous outcome changed after commitment",
        );
    }
    check_staged_prefix(
        &path.with_extension("next"),
        &envelope(OUTCOME, &out)?,
        "conflicting uncommitted continuous outcome; preserving evidence",
    )?;
    write_metadata(&path, OUTCOME, &out)
}
fn read_outcome(run: &Path, o: &Owner, name: &str) -> Result<Option<Value>> {
    let path = run.join(name);
    if !entry_present(&path)? {
        ensure(
            !(name == "continuous-terminal.bin" && entry_present(&path.with_extension("next"))?),
            "uncommitted terminal outcome is not equivalent to a living recoverable session; preserving run",
        )?;
        return Ok(None);
    }
    let out: Outcome = read_metadata(&path, OUTCOME)?;
    ensure(
        out.baseline_sha256 == o.baseline_sha256 && out.request_sha256 == o.request_sha256,
        "continuous outcome/source binding differs",
    )?;
    check_staged_prefix(
        &path.with_extension("next"),
        &envelope(OUTCOME, &out)?,
        "conflicting staged continuous outcome; preserving run",
    )?;
    Ok(Some(out.value))
}
fn session_seeds(base: &CheckpointSeedsV1, r: &ResidentContinuousRequest, consumed: bool) -> Result<CheckpointSeedsV1> {
    let mut s = base.clone();
    s.reserve(r.seed_range[0], r.seed_range[1])?;
    if consumed {
        s.consume(r.seed_range[0])?;
    }
    Ok(s)
}
fn run_owner_kind(store: &Path) -> Result<Option<bool>> {
    let path = store.join(".run/run.json");
    if !entry_present(&path)? {
        ensure(!entry_present(&store.join(".run"))?, "resident run has no intact owner; preserving evidence")?;
        return Ok(None);
    }
    directory(&store.join(".run"))?;
    regular(&path, MAX_METADATA as u64)?;
    match read_json::<Value>(&path)?["kind"].as_str() {
        Some(KIND) => Ok(Some(true)),
        Some("native-resident-serial-run-v1") => Ok(Some(false)),
        _ => Err("unknown resident owner kind; preserving evidence".into()),
    }
}
pub(super) fn owns(store: &Path) -> Result<bool> {
    for (names, magic, legacy, is_init) in [
        ([INITIALIZATION, INITIALIZATION_NEXT], INIT, b"ALIFE-RES-INI-1\n", true),
        ([RETIREMENT, RETIREMENT_NEXT], RETIRE, RET_MAGIC, false),
    ] {
        let (mut present, mut id) = (false, None);
        for name in names {
            let p = store.join(name);
            if !entry_present(&p)? {
                continue;
            }
            present = true;
            regular(&p, MAX_META_ENV)?;
            let kind = match protocol::header_owner(&fs::read(p)?, magic, legacy) {
                protocol::HeaderOwner::Continuous => Some(true),
                protocol::HeaderOwner::Legacy => Some(false),
                protocol::HeaderOwner::Shared => None,
                protocol::HeaderOwner::Unknown => {
                    return Err("unknown resident metadata header; preserving evidence".into())
                }
            };
            if let Some(k) = kind {
                ensure(id.is_none_or(|old| old == k), "conflicting resident metadata kinds; preserving evidence")?;
                id = Some(k);
            }
        }
        if present {
            if let Some(k) = id.or(run_owner_kind(store)?) {
                return Ok(k);
            }
            ensure(is_init, "shared retirement prefix has no intact run owner; preserving evidence")?;
            return Ok(true);
        }
    }
    Ok(run_owner_kind(store)?.unwrap_or(false))
}
fn validate_owner(o: &Owner, store: &Path) -> Result<()> {
    ensure(
        o.schema == 1
            && o.kind == KIND
            && o.store == store
            && o.pid != 0
            && o.request_sha256 == hash(&serde_json::to_vec(&o.request)?),
        "same-individual run source/request/store mismatch",
    )?;
    validate_resident_continuous_request(&o.request, o.request.collection_cutoff_unix_seconds.saturating_sub(1))
}
fn owner(store: &Path) -> Result<Owner> {
    let p = store.join(".run/run.json");
    regular(&p, MAX_METADATA as u64)?;
    let o: Owner = read_json(&p)?;
    validate_owner(&o, store)?;
    Ok(o)
}
fn initial_wal(o: &Owner, base: &CurrentTrainingCheckpointV1) -> Result<SessionWal> {
    Ok(SessionWal {
        schema: 1,
        baseline_sha256: o.baseline_sha256.clone(),
        request_sha256: o.request_sha256.clone(),
        consumed: false,
        seeds: session_seeds(&base.seeds, &o.request, false)?,
    })
}
fn initial_frontier(o: &Owner) -> ContinuousFrontier {
    ContinuousFrontier {
        schema: 1,
        baseline_sha256: o.baseline_sha256.clone(),
        request_sha256: o.request_sha256.clone(),
        snapshot: None,
        previous_snapshot: None,
    }
}
fn initialization_report(store: &Path, digest: &str, bound: bool) -> Value {
    json!({"kind":"same-individual-initialization-aborted-v1","initialization_aborted":true,"cleanup_completed":true,
        "already_published_current":true,"candidate":store.join("current.alife-checkpoint"),"candidate_sha256":digest,
        "canonical_current_modified":false,"initialization_binding_verified":bound,"dispatched_sessions":0,
        "seeds_consumed":0,"new_request_allocation_committed":false,"temporary_budget":null,"neural_execution":false})
}
fn sampling_temperature(base: &CurrentTrainingCheckpointV1, r: &ResidentContinuousRequest) -> Result<f32> {
    Ok(protocol::effective_sampling_temperature(
        r.sampling_temperature,
        base.saved_training_sampling()?.map(|s| s.temperature),
    )?)
}

fn abort_initialization(store: &Path) -> Result<Value> {
    let (marker, pending, run) = (store.join(INITIALIZATION), store.join(INITIALIZATION_NEXT), store.join(".run"));
    let src = if marker.exists() { &marker } else { &pending };
    regular(src, MAX_META_ENV)?;
    let bytes = fs::read(src)?;
    if !marker.exists() && protocol::incomplete_stage(&bytes, INIT, MAX_METADATA as u64) {
        ensure(!run.exists(), "uncommitted continuous initialization cannot own a run")?;
        ensure(
            bytes.is_empty() || bytes.starts_with(INIT) || INIT.starts_with(&bytes),
            "unknown continuous initialization prefix",
        )?;
        let (current, digest) = read_current_hash(store)?;
        st::remove_file(&pending)?;
        sync_directory(store)?;
        ensure(hash_file(&current)? == digest, "Current changed during unbound continuous startup cleanup")?;
        return Ok(initialization_report(store, &digest, false));
    }
    let o: Owner = read_metadata(src, INIT)?;
    validate_owner(&o, store)?;
    let (current, base_bytes, base_hash) = read_current_bytes(store)?;
    ensure(base_hash == o.baseline_sha256, "Current changed during continuous initialization")?;
    let base = CurrentTrainingCheckpointV1::decode(&base_bytes).ok();
    let init_env = envelope(INIT, &o)?;
    if marker.exists() {
        check_staged_prefix(&pending, &init_env, "conflicting initialization stage")?;
    }
    if run.exists() {
        let f_env = envelope(FRONTIER, &initial_frontier(&o))?;
        let mut expected = BTreeMap::from([
            (PathBuf::from("run.json"), serde_json::to_vec(&o)?),
            (PathBuf::from("baseline.alife-checkpoint"), base_bytes),
            (PathBuf::from("continuous-frontier.bin"), f_env.clone()),
            (PathBuf::from("continuous-frontier.next"), f_env),
            (PathBuf::from(VALIDATION_DIR).join("lease"), VALIDATION_LEASE.to_vec()),
        ]);
        if let Some(wal) = base.as_ref().and_then(|b| initial_wal(&o, b).ok()) {
            let w_env = envelope(WAL, &wal)?;
            for n in ["seed-wal.bin", "seed-wal.next"] {
                expected.insert(PathBuf::from(n), w_env.clone());
            }
        }
        let mut dirs = BTreeSet::from([
            PathBuf::from(VALIDATION_DIR),
            PathBuf::from(VALIDATION_DIR).join("work"),
            PathBuf::from(VALIDATION_DIR).join("work/world-assets"),
        ]);
        if let Some(life) = base.as_ref().and_then(|b| b.life.as_ref()) {
            add_life_expected(life, &PathBuf::from(VALIDATION_DIR).join("work"), &mut expected, &mut dirs, true)?;
        }
        validate_expected_tree(&run, &run, &expected, &dirs)?;
        st::remove_dir_all(&run)?;
        sync_directory(store)?;
    }
    ensure(hash_file(&current)? == o.baseline_sha256, "Current changed during continuous startup cleanup")?;
    if pending.exists() {
        check_staged_prefix(&pending, &init_env, "conflicting initialization stage")?;
        st::remove_file(pending)?;
    }
    if marker.exists() {
        st::remove_file(marker)?;
    }
    sync_directory(store)?;
    Ok(initialization_report(store, &o.baseline_sha256, true))
}

pub fn run_resident_continuous_care(store: &Path, req: ResidentContinuousRequest) -> Result<Value> {
    validate_resident_continuous_request(&req, now_seconds()?)?;
    let _lease = store_lease(store)?;
    let store = store.canonicalize()?;
    ensure(
        !initialization_pending(&store)? && !retirement_pending(&store)? && !entry_present(&store.join(".run"))?,
        "recover/finish existing work before a same-individual producer",
    )?;
    let (current, base_bytes, base_hash) = read_current_bytes(&store)?;
    CurrentTrainingCheckpointV1::decode(&base_bytes)?.require_training_session_nonce(req.seed_range[0])?;
    let o = Owner {
        schema: 1,
        kind: KIND.into(),
        store: store.clone(),
        pid: std::process::id(),
        baseline_sha256: base_hash,
        request_sha256: hash(&serde_json::to_vec(&req)?),
        request: req.clone(),
    };
    let init_bytes = envelope(INIT, &o)?;
    ensure(
        (init_bytes.len() as u64).saturating_mul(2) <= req.max_temporary_bytes,
        "initialization staging exceeds budget",
    )?;
    write_new(&store.join(INITIALIZATION_NEXT), &init_bytes)?;
    replace(&store.join(INITIALIZATION_NEXT), &store.join(INITIALIZATION))?;
    let run = store.join(".run");
    fs::create_dir(&run)?;
    sync_directory(&store)?;
    let budget = st::OutputBudget::register(&run, req.max_temporary_bytes)?;
    const _: () = assert!(super::super::continuous_world::MAX_PROFILE_BYTES as u64 <= RECOVERY_HEADROOM);
    let mut profile =
        super::super::continuous_world::RuntimeProfile::from_environment(&run.join("live"), req.seed_range[0]);
    let init_cap = budget.reserve(init_bytes.len() as u64)?;
    let _val = current::validation_scope(&run)?;
    write_new(&run.join("run.json"), &serde_json::to_vec(&o)?)?;
    write_new(&run.join("baseline.alife-checkpoint"), &base_bytes)?;
    let baseline = read_current_training_checkpoint(&current)?;
    let actual_temp = sampling_temperature(&baseline, &req)?;
    let _rec_cap = budget.reserve(RECOVERY_HEADROOM)?;
    let (mut wal, mut frontier) = (initial_wal(&o, &baseline)?, initial_frontier(&o));
    write_metadata(&run.join("seed-wal.bin"), WAL, &wal)?;
    write_metadata(&run.join("continuous-frontier.bin"), FRONTIER, &frontier)?;
    ensure(
        fs::read(store.join(INITIALIZATION))? == init_bytes && hash_file(&current)? == o.baseline_sha256,
        "continuous initialization or canonical Current changed",
    )?;
    st::remove_file(store.join(INITIALIZATION))?;
    sync_directory(&store)?;
    drop(init_cap);
    ensure(
        now_seconds()? < req.collection_cutoff_unix_seconds && !run.join("STOP").exists(),
        "continuous collection stopped before session dispatch",
    )?;
    wal.consumed = true;
    wal.seeds = session_seeds(&baseline.seeds, &req, true)?;
    write_metadata(&run.join("seed-wal.bin"), WAL, &wal)?;
    let result = super::super::continuous_world::run_same_individual_world(
        &baseline,
        req.seed_range[0],
        &req,
        &run.join("live"),
        |handoff, life, progress| commit_snapshot(&run, &o, &baseline, &wal, &mut frontier, handoff, life, progress),
        |v| {
            if v["kind"] == "continuous-terminal-v1" {
                persist_outcome(&run, &o, "continuous-terminal.bin", &v)?;
            }
            emit(v);
            Ok(())
        },
        &mut profile,
    )?;
    ensure(hash_file(&current)? == o.baseline_sha256, "immutable Current changed during continuous producer")?;
    persist_outcome(&run, &o, "continuous-result.bin", &result)?;
    Ok(
        json!({"kind":"resident-continuous-finished-v1","session_nonce":req.seed_range[0],"retained_world_seed":baseline.seed,
        "dispatched_sessions":1,"seeds_consumed":1,"sampling_temperature":actual_temp,"requested_sampling_temperature":req.sampling_temperature,
        "last_validated_snapshot":frontier.snapshot,"producer":result,"terminal_event":read_outcome(&run,&o,"continuous-terminal.bin")?,
        "canonical_current_published":false,"temporary_budget":temporary_budget_report(&budget)?}),
    )
}

#[allow(clippy::too_many_arguments)]
fn commit_snapshot(
    run: &Path,
    o: &Owner,
    base: &CurrentTrainingCheckpointV1,
    wal: &SessionWal,
    frontier: &mut ContinuousFrontier,
    handoff: alife_training::FoundationTrainingHandoffV1,
    life: &Path,
    prog: SameIndividualProgressV1,
) -> Result<()> {
    let temp = sampling_temperature(base, &o.request)?;
    protocol::snapshot_boundary(wal.consumed, &o.request, &prog, temp, now_seconds()?)
        .map_err(|r| format!("continuous snapshot exceeds request/session/finalization boundary: {r}"))?;
    if let Some(old) = &frontier.snapshot {
        let p = &old.state.progress;
        ensure(
            prog.trained_rows >= p.trained_rows
                && prog.completed_updates >= p.completed_updates
                && prog.world_tick >= p.world_tick,
            "continuous snapshot progress rolled backwards",
        )?;
    }
    let cp = seal_same_individual_training_checkpoint(
        base,
        &fs::read(run.join("baseline.alife-checkpoint"))?,
        handoff,
        life,
        prog,
        wal.seeds.clone(),
    )?;
    let bytes = cp.encode()?;
    let state = cp.same_individual.clone().ok_or("continuous snapshot tag missing")?;
    let file = format!(
        "checkpoint-{}-{}-{}.alife-checkpoint",
        cp.handoff.policy_version, state.progress.completed_updates, state.progress.world_tick
    );
    let path = run.join(&file);
    if path.exists() {
        regular(&path, MAX_CP)?;
        ensure(fs::read(&path)? == bytes, "continuous snapshot output collision")?;
    } else {
        let pending = path.with_extension("pending");
        write_new(&pending, &bytes)?;
        ensure(read_current_training_checkpoint(&pending)? == cp, "continuous snapshot changed on full admission")?;
        replace(&pending, &path)?;
    }
    let next = ContinuousSnapshot { file, sha256: hash(&bytes), policy: cp.handoff.policy_version, state };
    if frontier.snapshot.as_ref().is_some_and(|old| old.file == next.file) {
        return Ok(());
    }
    let obsolete = frontier.previous_snapshot.take();
    frontier.previous_snapshot = frontier.snapshot.take();
    frontier.snapshot = Some(next.clone());
    write_metadata(&run.join("continuous-frontier.bin"), FRONTIER, frontier)?;
    if let Some(old) = obsolete {
        retire_obsolete_snapshot(run, &old.file, &old.sha256, "obsolete continuous snapshot changed; preserving it")?;
    }
    emit(
        json!({"kind":"same-individual-snapshot-committed-v1","snapshot":next,"canonical_current_published":false,"neural_execution":false}),
    );
    Ok(())
}

fn admitted_run(store: &Path) -> Result<(Owner, CurrentTrainingCheckpointV1, SessionWal, ContinuousFrontier)> {
    let (o, run) = (owner(store)?, store.join(".run"));
    directory(&run)?;
    let bp = run.join("baseline.alife-checkpoint");
    regular(&bp, MAX_CP)?;
    ensure(hash_file(&bp)? == o.baseline_sha256, "continuous baseline copy changed")?;
    let base = read_current_training_checkpoint(&bp)?;
    base.require_living_continuation()?;
    let wal: SessionWal = read_metadata(&run.join("seed-wal.bin"), WAL)?;
    let fr: ContinuousFrontier = read_metadata(&run.join("continuous-frontier.bin"), FRONTIER)?;
    ensure(
        wal.schema == 1
            && fr.schema == 1
            && wal.baseline_sha256 == o.baseline_sha256
            && fr.baseline_sha256 == o.baseline_sha256
            && wal.request_sha256 == o.request_sha256
            && fr.request_sha256 == o.request_sha256
            && wal.seeds == session_seeds(&base.seeds, &o.request, wal.consumed)?,
        "continuous WAL/frontier/source binding mismatch",
    )?;
    Ok((o, base, wal, fr))
}
fn restored_snapshot(
    run: &Path,
    o: &Owner,
    base: &CurrentTrainingCheckpointV1,
    wal: &SessionWal,
    s: &ContinuousSnapshot,
) -> Result<CurrentTrainingCheckpointV1> {
    let p = &s.state.progress;
    ensure(
        wal.consumed
            && p.session_nonce == o.request.seed_range[0]
            && p.trained_rows <= o.request.total_trained_decisions as u64
            && p.sampling_temperature.to_bits() == sampling_temperature(base, &o.request)?.to_bits()
            && s.state.baseline_current_sha256 == o.baseline_sha256
            && s.state.baseline_policy_version == base.handoff.policy_version
            && s.state.baseline_actor_optimizer_step == base.handoff.actor.optimizer_step
            && s.state.baseline_value_optimizer_step == base.handoff.value.optimizer_step
            && s.file == format!("checkpoint-{}-{}-{}.alife-checkpoint", s.policy, p.completed_updates, p.world_tick),
        "continuous retained snapshot lineage/counter metadata mismatch",
    )?;
    let path = run.join(&s.file);
    regular(&path, MAX_CP)?;
    ensure(hash_file(&path)? == s.sha256, "continuous committed snapshot changed")?;
    let saved = read_current_training_checkpoint(&path)?;
    ensure(
        saved.same_individual.as_ref() == Some(&s.state)
            && saved.handoff.policy_version == s.policy
            && saved.seed == base.seed
            && saved.founder_seed_base == base.founder_seed_base
            && saved.seeds == wal.seeds,
        "continuous snapshot differs from exact saved progress/heads/private state",
    )?;
    let checked = base.same_individual_successor(
        &fs::read(run.join("baseline.alife-checkpoint"))?,
        saved.handoff.clone(),
        saved.life.clone().ok_or("snapshot life missing")?,
        p.clone(),
        wal.seeds.clone(),
    )?;
    ensure(checked.encode()? == saved.encode()?, "continuous snapshot changed its source-relative identity")?;
    Ok(saved)
}
fn resolve_checkpoint(
    run: &Path,
    o: &Owner,
    base: CurrentTrainingCheckpointV1,
    wal: &SessionWal,
    fr: &ContinuousFrontier,
) -> Result<(CurrentTrainingCheckpointV1, Option<Value>, Option<Value>)> {
    let mut cp = match &fr.snapshot {
        Some(s) => restored_snapshot(run, o, &base, wal, s)?,
        None => base,
    };
    cp.seeds = wal.seeds.clone();
    let term = read_outcome(run, o, "continuous-terminal.bin")?;
    let res = read_outcome(run, o, "continuous-result.bin")?;
    let cp = if let Some(ev) = &term {
        ensure(wal.consumed, "terminal observation without a dispatched continuous session")?;
        cp.with_terminal_disposition(&o.baseline_sha256, &o.request_sha256, o.request.seed_range[0], ev.clone())?
    } else {
        ensure(
            !res.as_ref().is_some_and(|r| r["terminal"] == true),
            "terminal producer result lacks its durable observation; preserving run",
        )?;
        cp
    };
    Ok((cp, term, res))
}

pub(super) fn recover_locked(store: &Path) -> Result<Value> {
    if initialization_pending(store)? {
        return abort_initialization(store);
    }
    if retirement_pending(store)? {
        return finish_locked(store);
    }
    let (o, run) = (owner(store)?, store.join(".run"));
    let budget = st::OutputBudget::register(&run, o.request.max_temporary_bytes)?;
    let _val = current::validation_scope(&run)?;
    let (o, base, wal, fr) = admitted_run(store)?;
    let (current, cur_hash) = read_current_hash(store)?;
    let cand = run.join("recovered-current.alife-checkpoint");
    let (cp, term, res) = resolve_checkpoint(&run, &o, base, &wal, &fr)?;
    let bytes = cp.encode()?;
    let after = hash(&bytes);
    if cur_hash != o.baseline_sha256 {
        let intent: RecoveryIntent = read_metadata(&run.join("recovery-intent.bin"), INTENT)?;
        ensure(
            intent.baseline_sha256 == o.baseline_sha256
                && intent.request_sha256 == o.request_sha256
                && intent.after_sha256 == cur_hash
                && after == cur_hash
                && fs::read(&current)? == bytes,
            "Current changed outside exact continuous recovery publication",
        )?;
        read_current_training_checkpoint(&current)?;
    } else {
        publish_recovery_candidate(&cand, &bytes)?;
        let intent = RecoveryIntent {
            baseline_sha256: o.baseline_sha256,
            request_sha256: o.request_sha256,
            after_sha256: after.clone(),
        };
        write_metadata(&run.join("recovery-intent.bin"), INTENT, &intent)?;
    }
    Ok(json!({"kind":"same-individual-recovery-v1","candidate":if cur_hash == after {current} else {cand},
        "candidate_sha256":after,"already_published_current":cur_hash == after,"session_nonce":o.request.seed_range[0],
        "retained_world_seed":cp.seed,"dispatched_sessions":u8::from(wal.consumed),"seeds_consumed":u8::from(wal.consumed),
        "same_individual":cp.same_individual,"retained_session_trained_rows":fr.snapshot.as_ref().map_or(0,|s| s.state.progress.trained_rows),
        "retained_session_updates":fr.snapshot.as_ref().map_or(0,|s| s.state.progress.completed_updates),
        "uncheckpointed_updates_restored":false,"neural_execution":false,"canonical_current_published":false,
        "terminal_event":term,"producer_result":res,"terminal_disposition":cp.terminal_disposition,
        "temporary_budget":temporary_budget_report(&budget)?}))
}

fn inventory(
    root: &Path,
    path: &Path,
    files: &mut BTreeMap<PathBuf, String>,
    dirs: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    directory(path)?;
    for entry in fs::read_dir(path)? {
        let p = entry?.path();
        let rel = p.strip_prefix(root)?.to_path_buf();
        if fs::symlink_metadata(&p)?.is_dir() {
            dirs.insert(rel);
            inventory(root, &p, files, dirs)?;
        } else {
            regular(&p, MAX_CP)?;
            files.insert(rel, hash_file(&p)?);
        }
    }
    Ok(())
}
fn checkpoint_output_owned(run: &Path, name: &str, o: &Owner) -> Result<bool> {
    let Some(stem) = name
        .strip_suffix(".alife-checkpoint")
        .or_else(|| name.strip_suffix(".pending"))
        .and_then(|s| s.strip_prefix("checkpoint-"))
    else {
        return Ok(false);
    };
    let Ok(parts) = stem.split('-').map(str::parse::<u64>).collect::<std::result::Result<Vec<_>, _>>() else {
        return Ok(false);
    };
    if parts.len() != 3 {
        return Ok(false);
    }
    let p = run.join(name);
    regular(&p, MAX_CP)?;
    let b = fs::read(p)?;
    if name.ends_with(".pending") && protocol::incomplete_stage(&b, b"ALIFE-CURRENT-1\n", MAX_CP - 56) {
        return Ok(true);
    }
    let saved = CurrentTrainingCheckpointV1::decode(&b)?;
    let Some(tag) = saved.same_individual.as_ref() else { return Ok(false) };
    Ok(tag.baseline_current_sha256 == o.baseline_sha256
        && tag.progress.session_nonce == o.request.seed_range[0]
        && saved.handoff.policy_version == parts[0]
        && tag.progress.completed_updates == parts[1]
        && tag.progress.world_tick == parts[2]
        && tag.progress.trained_rows <= o.request.total_trained_decisions as u64)
}

pub(super) fn finish_locked(store: &Path) -> Result<Value> {
    if initialization_pending(store)? {
        return abort_initialization(store);
    }
    let (current, cur_hash) = read_current_hash(store)?;
    let (run, marker, pending) = (store.join(".run"), store.join(RETIREMENT), store.join(RETIREMENT_NEXT));
    let rec: ContinuousRetirement = if marker.exists() {
        read_metadata(&marker, RETIRE)?
    } else {
        let o = owner(store)?;
        let budget = st::OutputBudget::register(&run, o.request.max_temporary_bytes)?;
        let _val = current::validation_scope(&run)?;
        let (o, base, wal, fr) = admitted_run(store)?;
        let intent: RecoveryIntent = read_metadata(&run.join("recovery-intent.bin"), INTENT)?;
        let (exp, _, _) = resolve_checkpoint(&run, &o, base, &wal, &fr)?;
        let exp_bytes = exp.encode()?;
        ensure(
            intent.baseline_sha256 == o.baseline_sha256
                && intent.request_sha256 == o.request_sha256
                && intent.after_sha256 == cur_hash
                && hash(&exp_bytes) == cur_hash
                && read_current_training_checkpoint(&current)?.encode()? == exp_bytes,
            "continuous cleanup requires exact published recovery Current",
        )?;
        let (mut files, mut directories) = (BTreeMap::new(), BTreeSet::new());
        inventory(&run, &run, &mut files, &mut directories)?;
        const KNOWN: &[&str] = &[
            "run.json",
            "baseline.alife-checkpoint",
            "seed-wal.bin",
            "seed-wal.next",
            "continuous-frontier.bin",
            "continuous-frontier.next",
            "recovery-intent.bin",
            "recovery-intent.next",
            "recovered-current.alife-checkpoint",
            "recovered-current.pending",
            "STOP",
            "live",
            VALIDATION_DIR,
            "continuous-terminal.bin",
            "continuous-terminal.next",
            "continuous-result.bin",
            "continuous-result.next",
        ];
        for entry in fs::read_dir(&run)? {
            let e = entry?;
            let fname = e.file_name();
            let n = fname.to_str().ok_or("non UTF8 continuous entry")?;
            ensure(
                KNOWN.contains(&n) || checkpoint_output_owned(&run, n, &o)?,
                "unknown continuous entry; preserving run",
            )?;
            if n == VALIDATION_DIR {
                validate_completed_validation_workspace(&e.path())?;
            }
        }
        let rec = ContinuousRetirement {
            schema: 1,
            kind: "same-individual-retirement-v1".into(),
            store: store.to_path_buf(),
            current_sha256: cur_hash.clone(),
            max_temporary_bytes: o.request.max_temporary_bytes,
            files,
            directories,
        };
        let bytes = envelope(RETIRE, &rec)?;
        let _cap = budget.reserve((bytes.len() as u64).saturating_mul(2))?;
        if pending.exists() {
            if check_staged_prefix(&pending, &bytes, "conflicting continuous retirement stage")? != bytes.len() as u64 {
                st::remove_file(&pending)?;
                write_new(&pending, &bytes)?;
            }
        } else {
            write_new(&pending, &bytes)?;
        }
        replace(&pending, &marker)?;
        rec
    };
    ensure(
        rec.schema == 1
            && rec.kind == "same-individual-retirement-v1"
            && rec.store == store
            && rec.current_sha256 == cur_hash,
        "continuous retirement no longer binds this store/Current",
    )?;
    if run.exists() {
        let _b = st::OutputBudget::register(&run, rec.max_temporary_bytes)?;
        let (mut files, mut dirs) = (BTreeMap::new(), BTreeSet::new());
        inventory(&run, &run, &mut files, &mut dirs)?;
        ensure(
            files.iter().all(|(p, h)| rec.files.get(p) == Some(h)) && dirs.is_subset(&rec.directories),
            "continuous retirement tree changed; preserving remaining work",
        )?;
        st::remove_dir_all(&run)?;
        sync_directory(store)?;
    }
    ensure(hash_file(&current)? == cur_hash, "Current changed during continuous retirement")?;
    if pending.exists() {
        regular(&pending, MAX_META_ENV)?;
        ensure(fs::read(&pending)? == envelope(RETIRE, &rec)?, "continuous retirement pending changed")?;
        st::remove_file(pending)?;
    }
    st::remove_file(marker)?;
    sync_directory(store)?;
    Ok(json!({"kind":"same-individual-cleanup-v1","removed_run":true,"cleanup_completed":true,
        "current_sha256":cur_hash,"canonical_current_modified":false,"neural_execution":false}))
}
