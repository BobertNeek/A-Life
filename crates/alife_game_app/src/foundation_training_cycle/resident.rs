//! Opt-in finite resident learner; canonical Current stays immutable until owner publication.
use super::*;
use alife_storage as st;
use alife_training::{CheckpointSeedsV1, MAX_CURRENT_CHECKPOINT_BYTES as MAX_CP};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{ErrorKind, Read, Write},
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const MAX_METADATA: usize = 1024 * 1024;
const MAX_META_ENV: u64 = (MAX_METADATA + 56) as u64;
const MAX_EPISODES: usize = 4096;
const WAL_MAGIC: &[u8; 16] = b"ALIFE-RES-WAL-1\n";
const MAN_MAGIC: &[u8; 16] = b"ALIFE-RES-MAN-1\n";
const REC_MAGIC: &[u8; 16] = b"ALIFE-RES-REC-1\n";
const RET_MAGIC: &[u8; 16] = b"ALIFE-RES-RET-1\n";
const RETIREMENT: &str = "resident-retirement.bin";
const RETIREMENT_NEXT: &str = "resident-retirement.next";
const VALIDATION_DIR: &str = "alife-current-private-validation-v1";
const VALIDATION_LEASE: &[u8] = b"alife-current-private-validation-v1\n";
const RECOVERY_HEADROOM: u64 = 2 * MAX_CP + 3 * MAX_META_ENV + 128;
const STARTUP_METADATA_HEADROOM: u64 = 3 * MAX_META_ENV + 128;

mod initialization;
use initialization::{initialization_pending, INITIALIZATION, INITIALIZATION_NEXT};
#[path = "continuous_store.rs"]
mod continuous_store;
pub use continuous_store::*;

pub(super) struct ResidentLearner {
    pub trainer: FoundationTrainer,
    pub value: PpoTrainingState,
    pub asset: FoundationWeightAsset,
    pub next_policy: u64,
    pub founder_seed_base: u64,
}
pub(super) struct ResidentEpisode {
    pub learner: ResidentLearner,
    pub receipt: FoundationCycleReceipt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidentSerialRow {
    pub lesson: FoundationTeacherLesson,
    pub decisions: usize,
    #[serde(default)]
    pub food_need_condition: crate::FoundationFoodNeedCondition,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidentSerialRequest {
    pub schema: u16,
    pub seed_range: [u64; 2],
    pub rows: Vec<ResidentSerialRow>,
    pub checkpoint_every_episodes: usize,
    pub sampling_temperature: f32,
    pub collection_cutoff_unix_seconds: u64,
    pub max_temporary_bytes: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedWal {
    schema: u16,
    baseline_sha256: String,
    request_sha256: String,
    dispatched: usize,
    seeds: CheckpointSeedsV1,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    file: String,
    sha256: String,
    policy: u64,
    completed_episodes: usize,
    trained_rows: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u16,
    baseline_sha256: String,
    request_sha256: String,
    request: ResidentSerialRequest,
    snapshot: Option<Snapshot>,
    previous_snapshot: Option<Snapshot>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RetiredEntry {
    name: String,
    directory: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    binding_sha256: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Retirement {
    schema: u16,
    kind: String,
    store: PathBuf,
    current_sha256: String,
    policy_version: u64,
    baseline_sha256: String,
    request_sha256: String,
    dispatched: usize,
    retained: usize,
    max_temporary_bytes: u64,
    entries: Vec<RetiredEntry>,
}

fn now_seconds() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn hash_file(path: &Path) -> Result<String> {
    let (mut f, mut h, mut buf) = (fs::File::open(path)?, Sha256::new(), [0u8; 64 * 1024]);
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => h.update(&buf[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(format!("{:x}", h.finalize()))
}
#[cfg(windows)]
fn reparse(m: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    m.file_attributes() & 0x400 != 0
}
#[cfg(not(windows))]
fn reparse(m: &fs::Metadata) -> bool {
    m.file_type().is_symlink()
}
fn regular(path: &Path, limit: u64) -> Result<()> {
    let m = fs::symlink_metadata(path)?;
    ensure(m.is_file() && m.len() <= limit && !reparse(&m), "resident input must be a bounded regular file")
}
fn directory(path: &Path) -> Result<()> {
    let m = fs::symlink_metadata(path)?;
    ensure(m.is_dir() && !reparse(&m), "resident directory aliases are refused")
}
fn entry_present(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}
fn read_current_hash(store: &Path) -> Result<(PathBuf, String)> {
    let p = store.join("current.alife-checkpoint");
    regular(&p, MAX_CP)?;
    Ok((p.clone(), hash_file(&p)?))
}
fn read_current_bytes(store: &Path) -> Result<(PathBuf, Vec<u8>, String)> {
    let p = store.join("current.alife-checkpoint");
    regular(&p, MAX_CP)?;
    let b = fs::read(&p)?;
    let h = hash(&b);
    Ok((p, b, h))
}
fn rm_regular(path: &Path, limit: u64) -> Result<()> {
    if entry_present(path)? {
        regular(path, limit)?;
        st::remove_file(path)?;
    }
    Ok(())
}
fn sync_directory(path: &Path) -> Result<()> {
    #[cfg(not(windows))]
    fs::File::open(path)?.sync_all()?;
    #[cfg(windows)]
    let _ = path;
    Ok(())
}
fn replace(from: &Path, to: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};
        let wide = |p: &Path| p.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<_>>();
        let (a, b) = (wide(from), wide(to));
        st::replace_with(from, to, || {
            let flags = MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH;
            if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), flags) } == 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        })?;
    }
    #[cfg(not(windows))]
    st::rename(from, to)?;
    sync_directory(to.parent().ok_or("resident publication lacks parent")?)
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    st::write_all(path, &mut f, bytes)?;
    f.sync_all()?;
    sync_directory(path.parent().ok_or("resident output lacks parent")?)
}
fn envelope<T: Serialize>(magic: &[u8; 16], value: &T) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(value)?;
    ensure(payload.len() <= MAX_METADATA, "resident metadata exceeds 1 MiB")?;
    let mut out = Vec::with_capacity(56 + payload.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&payload));
    out.extend(payload);
    Ok(out)
}
fn write_metadata<T: Serialize>(path: &Path, magic: &[u8; 16], value: &T) -> Result<()> {
    let bytes = envelope(magic, value)?;
    let pending = path.with_extension("next");
    rm_regular(&pending, MAX_META_ENV)?;
    write_new(&pending, &bytes)?;
    replace(&pending, path)
}
fn read_metadata<T: serde::de::DeserializeOwned>(path: &Path, magic: &[u8; 16]) -> Result<T> {
    regular(path, MAX_META_ENV)?;
    let b = fs::read(path)?;
    ensure(
        b.len() >= 56
            && &b[..16] == magic
            && u64::from_le_bytes(b[16..24].try_into()?) == (b.len() - 56) as u64
            && Sha256::digest(&b[56..]).as_slice() == &b[24..56],
        "resident metadata length/digest mismatch",
    )?;
    Ok(serde_json::from_slice(&b[56..])?)
}
fn check_staged_prefix(path: &Path, expected: &[u8], msg: &str) -> Result<u64> {
    if !entry_present(path)? {
        return Ok(0);
    }
    regular(path, MAX_META_ENV)?;
    let existing = fs::read(path)?;
    ensure(expected.starts_with(&existing), msg)?;
    Ok(existing.len() as u64)
}
fn retire_obsolete_snapshot(run: &Path, file: &str, sha: &str, msg: &str) -> Result<()> {
    let p = run.join(file);
    regular(&p, MAX_CP)?;
    ensure(hash_file(&p)? == sha, msg)?;
    st::remove_file(p)?;
    sync_directory(run)
}
fn add_life_expected(
    life: &alife_training::CurrentLifeCheckpointV1,
    work: &Path,
    expected: &mut BTreeMap<PathBuf, Vec<u8>>,
    dirs: &mut BTreeSet<PathBuf>,
    strict: bool,
) -> Result<()> {
    expected.insert(work.join("world.json"), life.world_json.as_bytes().to_vec());
    expected.insert(work.join(".world.json.sleep-journal-v2.json"), life.sleep_journal_json.as_bytes().to_vec());
    for name in life.assets_base64.keys() {
        let p = Path::new(name);
        let ok = !name.is_empty()
            && !name.contains(['\\', ':'])
            && !name.split('/').any(|s| matches!(s, "" | "." | ".."))
            && p.components().all(|c| matches!(c, std::path::Component::Normal(_)));
        if !ok {
            ensure(!strict, "private initialization asset path is not canonical")?;
            continue;
        }
        let asset = work.join("world-assets").join(p);
        dirs.extend(asset.ancestors().skip(1).filter(|a| !a.as_os_str().is_empty()).map(Path::to_path_buf));
        match life.asset_bytes(name) {
            Ok(bytes) => {
                expected.insert(asset, bytes);
            }
            Err(err) if strict => return Err(err),
            Err(_) => {}
        }
    }
    Ok(())
}
fn validate_expected_tree(
    root: &Path,
    here: &Path,
    expected: &BTreeMap<PathBuf, Vec<u8>>,
    dirs: &BTreeSet<PathBuf>,
) -> Result<()> {
    directory(here)?;
    for entry in fs::read_dir(here)? {
        let path = entry?.path();
        let meta = fs::symlink_metadata(&path)?;
        let rel = path.strip_prefix(root)?;
        ensure(!reparse(&meta), "initialization output alias refused")?;
        if meta.is_dir() && dirs.contains(rel) {
            validate_expected_tree(root, &path, expected, dirs)?;
        } else if meta.is_file() {
            let bytes = expected.get(rel).ok_or("unknown initialization file; preserving evidence")?;
            ensure(
                meta.len() <= bytes.len() as u64 && bytes.starts_with(&fs::read(&path)?),
                "initialization output changed or a world already dispatched",
            )?;
        } else {
            return Err("unknown initialization directory/type; preserving evidence".into());
        }
    }
    Ok(())
}
fn publish_recovery_candidate(path: &Path, bytes: &[u8]) -> Result<()> {
    let root = path.parent().ok_or("resident recovery lacks parent")?;
    if path.exists() {
        regular(path, MAX_CP)?;
        if hash_file(path)? == hash(bytes) {
            return Ok(());
        }
        ensure(
            !root.join("recovery-intent.bin").exists()
                && alife_training::CurrentTrainingCheckpointV1::read(path).is_err(),
            "resident recovery output collision",
        )?;
        st::remove_file(path)?;
    }
    let pending = root.join("recovered-current.pending");
    rm_regular(&pending, MAX_CP)?;
    write_new(&pending, bytes)?;
    read_current_training_checkpoint(&pending)?;
    replace(&pending, path)
}
fn store_lease(store: &Path) -> Result<fs::File> {
    directory(store)?;
    let lock = store.join(".current.writer.lock");
    if lock.exists() {
        regular(&lock, 1)?;
    }
    let mut lease = fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(lock)?;
    lease.try_lock()?;
    if lease.metadata()?.len() == 0 {
        lease.write_all(&[0])?;
        lease.sync_all()?;
    }
    const ALLOWED: &[&str] = &[
        "current.alife-checkpoint",
        ".current.writer.lock",
        ".run",
        RETIREMENT,
        RETIREMENT_NEXT,
        INITIALIZATION,
        INITIALIZATION_NEXT,
    ];
    for entry in fs::read_dir(store)? {
        let name = entry?.file_name();
        ensure(
            name.to_str().is_some_and(|n| ALLOWED.contains(&n)),
            "resident store needs existing publication recovery or contains unknown entries",
        )?;
    }
    Ok(lease)
}
fn validate_request(r: &ResidentSerialRequest, now: u64) -> Result<()> {
    let [first, last] = r.seed_range;
    ensure(
        r.schema == 1
            && first != 0
            && first <= last
            && (1..=MAX_EPISODES).contains(&r.rows.len())
            && last - first >= (r.rows.len() - 1) as u64
            && (1..=MAX_EPISODES).contains(&r.checkpoint_every_episodes)
            && r.collection_cutoff_unix_seconds > now
            && r.collection_cutoff_unix_seconds <= now.saturating_add(86400)
            && r.max_temporary_bytes >= RECOVERY_HEADROOM + STARTUP_METADATA_HEADROOM,
        "invalid resident request/cadence/seed range/cutoff/budget",
    )?;
    cycle_ppo_config(r.sampling_temperature)?;
    for row in &r.rows {
        let limit = if row.lesson == FoundationTeacherLesson::Feeding { 36_000 } else { 128 };
        ensure(
            (1..=limit).contains(&row.decisions)
                && matches!(
                    row.lesson,
                    FoundationTeacherLesson::EatHeldFood
                        | FoundationTeacherLesson::EatReachableFood
                        | FoundationTeacherLesson::Feeding
                        | FoundationTeacherLesson::RelocatedFood
                ),
            "resident care supports finite Feeding worlds up to 36000 decisions; other care rows remain bounded at 128",
        )?;
        row.food_need_condition.validate_lesson(Some(row.lesson))?;
    }
    Ok(())
}
fn seeds_after(base: &CheckpointSeedsV1, r: &ResidentSerialRequest, dispatched: usize) -> Result<CheckpointSeedsV1> {
    ensure(dispatched <= r.rows.len(), "resident consumed cursor exceeds planned rows")?;
    let (mut seeds, [first, last]) = (base.clone(), r.seed_range);
    seeds.reserve(first, last)?;
    seeds.pending_range = (dispatched as u64 != last - first + 1).then_some([first + dispatched as u64, last]);
    seeds.validate()?;
    Ok(seeds)
}
fn logical_bytes(root: &Path) -> Result<u64> {
    directory(root)?;
    let mut sum = 0u64;
    for entry in fs::read_dir(root)? {
        let p = entry?.path();
        let m = fs::symlink_metadata(&p)?;
        ensure(!reparse(&m), "resident temporary alias refused")?;
        let n = if m.is_dir() {
            logical_bytes(&p)?
        } else if m.is_file() {
            m.len()
        } else {
            return Err("resident temporary special file refused".into());
        };
        sum = sum.checked_add(n).ok_or("resident temporary byte overflow")?;
    }
    Ok(sum)
}
fn emit(v: Value) {
    let _ = writeln!(std::io::stdout(), "{v}");
    let _ = std::io::stdout().flush();
}
fn row_summary(r: &FoundationCycleReceipt) -> Value {
    let cnt = |rows: &[usize]| rows.iter().filter(|row| **row < r.trained_replay_rows).count();
    let exact = match r.lesson {
        Some(FoundationTeacherLesson::EatHeldFood | FoundationTeacherLesson::EatReachableFood) => {
            Some(r.trained_held_food_consumption_events)
        }
        Some(FoundationTeacherLesson::Feeding) => r.feeding_food.as_ref().map(|f| cnt(&f.nourished_meal_rows)),
        Some(FoundationTeacherLesson::RelocatedFood) => r.food_relocation.as_ref().map(|f| cnt(&f.nourished_meal_rows)),
        _ => None,
    };
    let prior = r.semantic_prior.as_ref().map(|p| {
        json!({"backend":p.backend,"provider_identity":p.provider_identity,"context_contract":p.context_contract,
            "rich_information_required":p.rich_information_required,"requests":p.requests,"delivered_frames":p.delivered_frames,
            "cache_hits":p.cache_hits,"stale_replies":p.stale_replies,"failures":p.failures,"dropout_frames":p.dropout_frames,
            "prime_wait_ms":p.prime_wait_ms,"prime_timeouts":p.prime_timeouts,"empty_hint_frames":p.empty_hint_frames,
            "validated_provider_replies":p.validated_provider_replies,"decision_frames":p.decision_frames,
            "decision_frames_with_prior":p.decision_frames_with_prior,"decision_frames_without_prior":p.decision_frames_without_prior,
            "decision_frames_with_heard_language":p.decision_frames_with_heard_language,"unusable_hint_retry_requests":p.unusable_hint_retry_requests})
    });
    json!({"kind":"resident-provisional-episode-v1","seed":r.seed,"policy_version":r.policy_version,"lesson":r.lesson,
        "trained_rows":r.trained_replay_rows,"exact_trained_nourishing_events":exact,"generic_consumed_events":r.consumed_events,
        "full_relocation":r.food_relocation.as_ref().map(|f| f.lesson_completed),"actor_optimizer_step":r.actor_optimizer_step,
        "value_optimizer_step":r.value_optimizer_step,"requested_training_ticks":r.requested_training_ticks,
        "training_ticks":r.training_ticks,"captured_replay_rows":r.captured_replay_rows,"bootstrap_replay_rows":r.bootstrap_replay_rows,
        "terminal_death_tick":r.terminal_death_tick,"actor_optimizer_updates":r.actor_optimizer_updates,
        "value_optimizer_updates":r.value_optimizer_updates,"completed_epochs":r.completed_epochs,"teacher_cue_frames":r.teacher_cue_frames,
        "semantic_prior":prior,"collection_seconds":r.collection_seconds,"update_seconds":r.update_seconds,
        "causal_collection":r.causal_collection,"canonical_current_published":false,"durability":"provisional until a full snapshot commits"})
}
fn snapshot_episode(
    run: &Path,
    ep: &Path,
    done: &ResidentEpisode,
    wal: &SeedWal,
    man: &mut Manifest,
    trained_rows: usize,
) -> Result<Snapshot> {
    st::write(ep.join("actor-checkpoint.json"), serde_json::to_vec(&done.learner.trainer.checkpoint()?)?)?;
    st::write(
        ep.join("value-checkpoint.json"),
        serde_json::to_vec(&done.learner.value.checkpoint(done.learner.trainer.session())?)?,
    )?;
    write_json_pretty(ep.join("cycle.json"), &done.receipt)?;
    let cp = current::migrate_verified_native_frontier(ep, done.receipt.policy_version, wal.seeds.clone())?;
    let bytes = cp.encode()?;
    ensure(
        logical_bytes(run)?.checked_add(bytes.len() as u64).ok_or("resident snapshot budget overflow")?
            <= man.request.max_temporary_bytes,
        "resident temporary budget prevents snapshot; last snapshot/baseline retained",
    )?;
    let file = format!("checkpoint-{}.alife-checkpoint", done.receipt.policy_version);
    let path = run.join(&file);
    write_new(&path, &bytes)?;
    ensure(read_current_training_checkpoint(&path)? == cp, "resident snapshot changed during full admission")?;
    let next = Snapshot {
        file,
        sha256: hash(&bytes),
        policy: cp.handoff.policy_version,
        completed_episodes: wal.dispatched,
        trained_rows,
    };
    let obsolete = man.previous_snapshot.take();
    man.previous_snapshot = man.snapshot.take();
    man.snapshot = Some(next.clone());
    write_metadata(&run.join("resident-frontier.bin"), MAN_MAGIC, man)?;
    if let Some(old) = obsolete {
        retire_obsolete_snapshot(run, &old.file, &old.sha256, "resident prior snapshot changed; refusing retirement")?;
    }
    emit(json!({"kind":"resident-snapshot-committed-v1","snapshot":next,"canonical_current_published":false,
        "durability":"self-contained validated temporary snapshot; canonical publication remains with owner"}));
    Ok(next)
}

pub fn run_resident_serial_care(store: &Path, req: ResidentSerialRequest) -> Result<Value> {
    validate_request(&req, now_seconds()?)?;
    let _lease = store_lease(store)?;
    let store = store.canonicalize()?;
    ensure(
        !retirement_pending(&store)? && !initialization_pending(&store)?,
        "finish pending resident initialization/retirement before another producer",
    )?;
    let (current, base_bytes, base_hash) = read_current_bytes(&store)?;
    if let Ok(b) = alife_training::CurrentTrainingCheckpointV1::decode(&base_bytes) {
        b.require_fresh_cohort_continuation()?;
    }
    let run = store.join(".run");
    ensure(!entry_present(&run)?, "resident run already exists; recover it before another producer")?;
    let init_bytes = initialization::commit(&store, &base_hash, &req)?;
    fs::create_dir(&run)?;
    sync_directory(&store)?;
    let budget = st::OutputBudget::register(&run, req.max_temporary_bytes)?;
    let init_cap = budget.reserve(init_bytes.len() as u64)?;
    let _val = current::validation_scope(&run)?;
    let baseline = read_current_training_checkpoint(&current)?;
    let base_policy = baseline.handoff.policy_version;
    let req_hash = hash(&serde_json::to_vec(&req)?);
    let mut wal = SeedWal {
        schema: 1,
        baseline_sha256: base_hash.clone(),
        request_sha256: req_hash.clone(),
        dispatched: 0,
        seeds: seeds_after(&baseline.seeds, &req, 0)?,
    };
    envelope(WAL_MAGIC, &wal)?;
    let _rec_cap = budget.reserve(RECOVERY_HEADROOM)?;
    sync_directory(&store)?;
    let owner_json = json!({"schema":1,"kind":"native-resident-serial-run-v1","pid":std::process::id(),"baseline_sha256":base_hash,"request_sha256":req_hash});
    write_new(&run.join("run.json"), &serde_json::to_vec(&owner_json)?)?;
    let mut manifest = Manifest {
        schema: 1,
        baseline_sha256: base_hash.clone(),
        request_sha256: req_hash,
        request: req.clone(),
        snapshot: None,
        previous_snapshot: None,
    };
    write_metadata(&run.join("seed-wal.bin"), WAL_MAGIC, &wal)?;
    write_metadata(&run.join("resident-frontier.bin"), MAN_MAGIC, &manifest)?;
    let a = baseline.handoff.clone().admit()?;
    let mut state = Some(AdmittedCycleState {
        asset: a.foundation,
        policy_version: a.policy_version.checked_add(1).ok_or("policy overflow")?,
        restored_actor: Some(a.actor),
        restored_value: Some(a.value),
        founder_seed_base: baseline.founder_seed_base,
        objective_state_reset: false,
        objective_transition_from: None,
        resident: None,
    });
    ensure(
        fs::read(store.join(INITIALIZATION))? == init_bytes && hash_file(&current)? == base_hash,
        "resident initialization/current changed before dispatch",
    )?;
    st::remove_file(store.join(INITIALIZATION))?;
    sync_directory(&store)?;
    drop(init_cap);
    let (mut done_n, mut trained_rows, mut last_policy, mut stopped) = (0usize, 0usize, base_policy, false);
    for (idx, row) in req.rows.iter().enumerate() {
        if now_seconds()? >= req.collection_cutoff_unix_seconds || run.join("STOP").exists() {
            stopped = true;
            break;
        }
        ensure(logical_bytes(&run)? <= req.max_temporary_bytes, "resident temporary byte guard closed")?;
        let seed = req.seed_range[0].checked_add(idx as u64).ok_or("seed overflow")?;
        wal.seeds.consume(seed)?;
        wal.dispatched += 1;
        write_metadata(&run.join("seed-wal.bin"), WAL_MAGIC, &wal)?;
        let due = (idx + 1) % req.checkpoint_every_episodes == 0 || idx + 1 == req.rows.len();
        let ep = run.join(format!("episode-{idx:05}"));
        let timing =
            CycleStageTiming::from_environment(|| json!({"kind":"resident-episode","seed":seed,"checkpoint_due":due}));
        let admitted = state.take().ok_or("resident learner missing between episodes")?;
        let spec = CycleSpec {
            lesson: Some(row.lesson),
            sampling_temperature: req.sampling_temperature,
            preserve_final_life: due,
            food_need_condition: row.food_need_condition,
            retain_resident: true,
            ..CycleSpec::new(seed, row.decisions)
        };
        let outcome = crate::foundation_training_output::in_new_directory(
            &ep,
            || {
                timing.own_output(&ep);
                run_foundation_training_cycle_in_owned_output(&ep, &spec, admitted, &timing)
            },
            |e| record_cycle_failure(&ep, e, seed, row.decisions, None, Some(row.lesson)),
        )?;
        let FoundationCycleOutcome::Resident(done) = outcome else {
            return Err("resident cycle returned a nonresident result".into());
        };
        done_n += 1;
        trained_rows =
            trained_rows.checked_add(done.receipt.trained_replay_rows).ok_or("resident row count overflow")?;
        last_policy = done.receipt.policy_version;
        emit(row_summary(&done.receipt));
        if due {
            snapshot_episode(&run, &ep, &done, &wal, &mut manifest, trained_rows)?;
            ensure(hash_file(&current)? == base_hash, "immutable resident baseline changed")?;
        }
        let ResidentLearner { asset, next_policy, founder_seed_base, trainer, value } = done.learner;
        state = Some(AdmittedCycleState {
            asset: asset.clone(),
            policy_version: next_policy,
            restored_actor: None,
            restored_value: None,
            founder_seed_base,
            objective_state_reset: false,
            objective_transition_from: None,
            resident: Some(ResidentLearner { asset, next_policy, founder_seed_base, trainer, value }),
        });
        timing.finish(None);
        ensure(
            ep.parent() == Some(&run)
                && ep.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("episode-")),
            "resident cleanup target is not its owned episode",
        )?;
        logical_bytes(&ep)?;
        st::remove_dir_all(&ep)?;
        sync_directory(&run)?;
    }
    drop(state);
    Ok(json!({"kind":"resident-serial-finished-v1","stopped_at_boundary":stopped,"baseline_policy":base_policy,
        "provisional_policy":last_policy,"completed_provisional_episodes":done_n,"trained_provisional_rows":trained_rows,
        "last_validated_snapshot":manifest.snapshot,"seed_wal":run.join("seed-wal.bin"),
        "canonical_current_unchanged":hash_file(&current)?==base_hash,"canonical_current_published":false,
        "uncheckpointed_learning_may_be_lost":true}))
}

pub fn recover_resident_serial_checkpoint(store: &Path) -> Result<Value> {
    let _lease = store_lease(store)?;
    let store = store.canonicalize()?;
    if continuous_store::owns(&store)? {
        return continuous_store::recover_locked(&store);
    }
    if initialization_pending(&store)? {
        return initialization::abort(&store);
    }
    if retirement_pending(&store)? {
        drop(_lease);
        let fin = finish_resident_serial_run(&store)?;
        return Ok(json!({"kind":"resident-recovery-v1","already_published_current":true,
            "candidate":store.join("current.alife-checkpoint"),"candidate_sha256":fin["current_sha256"],
            "cleanup_completed":true,"temporary_budget":null,"neural_execution":false}));
    }
    let run = store.join(".run");
    directory(&run)?;
    let man: Manifest = read_metadata(&run.join("resident-frontier.bin"), MAN_MAGIC)?;
    let wal: SeedWal = read_metadata(&run.join("seed-wal.bin"), WAL_MAGIC)?;
    ensure(
        man.schema == 1
            && wal.schema == 1
            && wal.baseline_sha256 == man.baseline_sha256
            && wal.request_sha256 == man.request_sha256
            && hash(&serde_json::to_vec(&man.request)?) == man.request_sha256,
        "resident recovery source/request binding mismatch",
    )?;
    validate_request(&man.request, man.request.collection_cutoff_unix_seconds.saturating_sub(1))?;
    let budget = st::OutputBudget::register(&run, man.request.max_temporary_bytes)?;
    let _val = current::validation_scope(&run)?;
    rm_regular(&run.join("recovered-current.pending"), MAX_CP)?;
    let (current, cur_hash) = read_current_hash(&store)?;
    let rec_path = run.join("recovered-current.alife-checkpoint");
    if cur_hash != man.baseline_sha256 {
        let intent: Value = read_metadata(&run.join("recovery-intent.bin"), REC_MAGIC)?;
        ensure(
            intent["baseline_sha256"] == man.baseline_sha256
                && intent["request_sha256"] == man.request_sha256
                && intent["after_sha256"] == cur_hash,
            "canonical current changed outside this resident recovery",
        )?;
        read_current_training_checkpoint(&current)?;
        return Ok(json!({"kind":"resident-recovery-v1","already_published_current":true,"candidate":current,
            "candidate_sha256":cur_hash,"temporary_budget":temporary_budget_report(&budget)?,"neural_execution":false}));
    }
    let base = read_current_training_checkpoint(&current)?;
    ensure(
        seeds_after(&base.seeds, &man.request, wal.dispatched)? == wal.seeds,
        "resident WAL cursor/exclusion state is invalid",
    )?;
    let mut cp = if let Some(s) = &man.snapshot {
        ensure(
            s.file == format!("checkpoint-{}.alife-checkpoint", s.policy)
                && (1..=wal.dispatched.min(man.request.rows.len())).contains(&s.completed_episodes),
            "invalid resident snapshot reference",
        )?;
        let p = run.join(&s.file);
        regular(&p, MAX_CP)?;
        ensure(hash_file(&p)? == s.sha256, "resident committed snapshot changed")?;
        let saved = read_current_training_checkpoint(&p)?;
        let exp_pol = base.handoff.policy_version.checked_add(s.completed_episodes as u64).ok_or("policy overflow")?;
        let exp_seed =
            man.request.seed_range[0].checked_add(s.completed_episodes as u64 - 1).ok_or("snapshot seed overflow")?;
        ensure(
            saved.handoff.policy_version == exp_pol
                && saved.handoff.policy_version == s.policy
                && saved.seed == exp_seed
                && saved.seeds == seeds_after(&base.seeds, &man.request, s.completed_episodes)?
                && saved.founder_seed_base == base.founder_seed_base,
            "resident snapshot lineage/cursor mismatch",
        )?;
        saved
    } else {
        base
    };
    cp.seeds = wal.seeds;
    cp.validate()?;
    let bytes = cp.encode()?;
    let after = hash(&bytes);
    publish_recovery_candidate(&rec_path, &bytes)?;
    ensure(read_current_training_checkpoint(&rec_path)? == cp, "resident recovery candidate changed")?;
    let intent =
        json!({"baseline_sha256":man.baseline_sha256,"request_sha256":man.request_sha256,"after_sha256":after});
    write_metadata(&run.join("recovery-intent.bin"), REC_MAGIC, &intent)?;
    Ok(json!({"kind":"resident-recovery-v1","candidate":rec_path,"candidate_sha256":after,
        "policy_version":cp.handoff.policy_version,"actor_optimizer_step":cp.handoff.actor.optimizer_step,
        "value_optimizer_step":cp.handoff.value.optimizer_step,"seeds":cp.seeds,"already_published_current":false,
        "neural_execution":false,"weights_modified":false,"uncheckpointed_updates_restored":false,
        "canonical_current_published":false,"temporary_budget":temporary_budget_report(&budget)?}))
}

fn temporary_budget_report(b: &st::OutputBudget) -> Result<Value> {
    let u = b.usage()?;
    Ok(json!({"used":u.used,"reserved":u.reserved,"high_water":u.high_water,"limit":u.limit,
        "scope":"STORE/.run logical file bytes","sample":"this recovery invocation"}))
}
fn cleanup_entry_is_owned(name: &str, is_dir: bool, dispatched: usize) -> bool {
    if is_dir {
        return (0..dispatched).any(|i| name == format!("episode-{i:05}"));
    }
    matches!(
        name,
        "run.json"
            | "seed-wal.bin"
            | "seed-wal.next"
            | "resident-frontier.bin"
            | "resident-frontier.next"
            | "recovered-current.alife-checkpoint"
            | "recovered-current.pending"
            | "recovery-intent.bin"
            | "recovery-intent.next"
            | "STOP"
    ) || name
        .strip_prefix("checkpoint-")
        .and_then(|v| v.strip_suffix(".alife-checkpoint"))
        .is_some_and(|v| !v.is_empty() && v.bytes().all(|c| c.is_ascii_digit()))
}
fn retirement_pending(store: &Path) -> Result<bool> {
    Ok(entry_present(&store.join(RETIREMENT))? || entry_present(&store.join(RETIREMENT_NEXT))?)
}
fn validate_retirement(rec: &Retirement, store: &Path, cur_hash: &str) -> Result<()> {
    let hex64 = |v: &str| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit());
    ensure(
        rec.schema == 1
            && rec.kind == "native-resident-retirement-v1"
            && rec.store == store
            && rec.current_sha256 == cur_hash
            && hex64(&rec.current_sha256)
            && hex64(&rec.baseline_sha256)
            && hex64(&rec.request_sha256)
            && rec.dispatched <= MAX_EPISODES
            && rec.retained <= rec.dispatched
            && rec.max_temporary_bytes >= RECOVERY_HEADROOM + STARTUP_METADATA_HEADROOM,
        "resident retirement no longer binds the admitted current/store",
    )?;
    let mut names = BTreeSet::new();
    for e in &rec.entries {
        ensure(
            names.insert(e.name.as_str())
                && (cleanup_entry_is_owned(&e.name, e.directory, rec.dispatched)
                    || e.name == VALIDATION_DIR && e.directory)
                && !e.binding_sha256.as_ref().is_some_and(|d| !hex64(d) || e.directory),
            "invalid resident retirement entry inventory",
        )?;
    }
    let req = [
        "run.json",
        "seed-wal.bin",
        "resident-frontier.bin",
        "recovery-intent.bin",
        "recovered-current.alife-checkpoint",
    ];
    ensure(
        req.iter().all(|n| rec.entries.iter().any(|e| e.name == *n && !e.directory && e.binding_sha256.is_some())),
        "resident retirement lacks admitted binding entries",
    )
}
fn validate_retired_remainder(run: &Path, rec: &Retirement) -> Result<()> {
    directory(run)?;
    for item in fs::read_dir(run)? {
        let item = item?;
        let m = fs::symlink_metadata(item.path())?;
        let name = item.file_name().into_string().map_err(|_| "non-UTF8 retired entry")?;
        let e = rec
            .entries
            .iter()
            .find(|x| x.name == name)
            .ok_or("new unknown entry appeared during resident retirement")?;
        ensure(
            !reparse(&m) && m.is_dir() == e.directory && (m.is_file() || m.is_dir()),
            "retired entry changed type or became an alias",
        )?;
        if let Some(exp) = &e.binding_sha256 {
            regular(&item.path(), if name == "recovered-current.alife-checkpoint" { MAX_CP } else { MAX_META_ENV })?;
            ensure(hash_file(&item.path())? == *exp, "retired binding entry changed after cleanup commitment")?;
        }
        if name == VALIDATION_DIR {
            for child in fs::read_dir(item.path())? {
                let c = child?;
                ensure(c.file_name() == "lease", "unknown retired validation scratch entry")?;
                regular(&c.path(), 128)?;
                ensure(fs::read(c.path())? == VALIDATION_LEASE, "retired validation lease changed")?;
            }
        }
    }
    logical_bytes(run)?;
    Ok(())
}
pub fn finish_resident_serial_run(store: &Path) -> Result<Value> {
    let _lease = store_lease(store)?;
    let store = store.canonicalize()?;
    if continuous_store::owns(&store)? {
        return continuous_store::finish_locked(&store);
    }
    if initialization_pending(&store)? {
        return initialization::abort(&store);
    }
    let (current, cur_hash) = read_current_hash(&store)?;
    let (run, marker, pending) = (store.join(".run"), store.join(RETIREMENT), store.join(RETIREMENT_NEXT));
    let (committed, run_exists) = (entry_present(&marker)?, entry_present(&run)?);
    if !committed && !run_exists {
        ensure(!entry_present(&pending)?, "uncommitted resident retirement has no intact run")?;
        let cp = read_current_training_checkpoint(&current)?;
        return Ok(json!({"kind":"resident-cleanup-v1","removed_run":false,"already_clean":true,
            "current_sha256":cur_hash,"policy_version":cp.handoff.policy_version,
            "neural_execution":false,"canonical_current_modified":false}));
    }
    let (rec, budget) = if committed {
        let rec: Retirement = read_metadata(&marker, RET_MAGIC)?;
        validate_retirement(&rec, &store, &cur_hash)?;
        let b = if run_exists {
            directory(&run)?;
            Some(st::OutputBudget::register(&run, rec.max_temporary_bytes)?)
        } else {
            None
        };
        (rec, b)
    } else {
        let (rec, b) = prepare_retirement(&store, &cur_hash)?;
        validate_retirement(&rec, &store, &cur_hash)?;
        (rec, Some(b))
    };
    let bytes = envelope(RET_MAGIC, &rec)?;
    let pend_len =
        check_staged_prefix(&pending, &bytes, "complete/conflicting retirement staging; preserving evidence")?;
    let outside = if committed { fs::metadata(&marker)?.len() } else { bytes.len() as u64 } + pend_len;
    let _cap = budget.as_ref().map(|b| b.reserve(outside)).transpose()?;
    if run_exists {
        validate_retired_remainder(&run, &rec)?;
    }
    if !committed {
        write_metadata(&marker, RET_MAGIC, &rec)?;
    }
    rm_regular(&pending, MAX_META_ENV)?;
    if run_exists {
        st::remove_dir_all(&run)?;
        sync_directory(&store)?;
    }
    ensure(hash_file(&current)? == rec.current_sha256, "canonical current changed during retirement; marker retained")?;
    st::remove_file(&marker)?;
    sync_directory(&store)?;
    Ok(json!({"kind":"resident-cleanup-v1","removed_run":run_exists,"already_clean":!run_exists,
        "retirement_completed":true,"current_sha256":cur_hash,"policy_version":rec.policy_version,
        "dispatched_worlds":rec.dispatched,"retained_episodes":rec.retained,
        "uncheckpointed_work_may_be_lost":rec.dispatched>rec.retained,
        "neural_execution":false,"canonical_current_modified":false}))
}
fn prepare_retirement(store: &Path, cur_hash: &str) -> Result<(Retirement, st::OutputBudget)> {
    let (current, run) = (store.join("current.alife-checkpoint"), store.join(".run"));
    directory(&run)?;
    let man: Manifest = read_metadata(&run.join("resident-frontier.bin"), MAN_MAGIC)?;
    validate_request(&man.request, man.request.collection_cutoff_unix_seconds.saturating_sub(1))?;
    let budget = st::OutputBudget::register(&run, man.request.max_temporary_bytes)?;
    let _val = current::validation_scope(&run)?;
    let cp = read_current_training_checkpoint(&current)?;
    let wal: SeedWal = read_metadata(&run.join("seed-wal.bin"), WAL_MAGIC)?;
    let intent: Value = read_metadata(&run.join("recovery-intent.bin"), REC_MAGIC)?;
    regular(&run.join("run.json"), MAX_METADATA as u64)?;
    let owner: Value = read_json(&run.join("run.json"))?;
    let cand = run.join("recovered-current.alife-checkpoint");
    regular(&cand, MAX_CP)?;
    ensure(
        man.schema == 1
            && wal.schema == 1
            && owner["schema"] == 1
            && owner["kind"] == "native-resident-serial-run-v1"
            && owner["baseline_sha256"] == man.baseline_sha256
            && owner["request_sha256"] == man.request_sha256
            && wal.baseline_sha256 == man.baseline_sha256
            && wal.request_sha256 == man.request_sha256
            && hash(&serde_json::to_vec(&man.request)?) == man.request_sha256
            && intent["baseline_sha256"] == man.baseline_sha256
            && intent["request_sha256"] == man.request_sha256
            && intent["after_sha256"] == cur_hash
            && hash_file(&cand)? == cur_hash
            && read_current_training_checkpoint(&cand)? == cp
            && wal.dispatched <= man.request.rows.len()
            && cp.seeds == wal.seeds,
        "resident cleanup is not bound to the published full current/seed cursor",
    )?;
    let mut entries = Vec::new();
    for entry in fs::read_dir(&run)? {
        let entry = entry?;
        let m = fs::symlink_metadata(entry.path())?;
        let name = entry.file_name().into_string().map_err(|_| "non-UTF8 resident cleanup entry")?;
        if name == VALIDATION_DIR {
            validate_completed_validation_workspace(&entry.path())?;
        } else {
            ensure(
                !reparse(&m) && cleanup_entry_is_owned(&name, m.is_dir(), wal.dispatched),
                "unknown resident cleanup entry; preserving the run",
            )?;
        }
        let binding_sha256 = if name == "recovered-current.alife-checkpoint" {
            Some(cur_hash.to_string())
        } else if matches!(name.as_str(), "run.json" | "seed-wal.bin" | "resident-frontier.bin" | "recovery-intent.bin")
        {
            Some(hash_file(&entry.path())?)
        } else {
            None
        };
        entries.push(RetiredEntry { name, directory: m.is_dir(), binding_sha256 });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    logical_bytes(&run)?;
    let rec = Retirement {
        schema: 1,
        kind: "native-resident-retirement-v1".into(),
        store: store.to_path_buf(),
        current_sha256: cur_hash.to_string(),
        policy_version: cp.handoff.policy_version,
        baseline_sha256: man.baseline_sha256,
        request_sha256: man.request_sha256,
        dispatched: wal.dispatched,
        retained: man.snapshot.as_ref().map_or(0, |s| s.completed_episodes),
        max_temporary_bytes: man.request.max_temporary_bytes,
        entries,
    };
    envelope(RET_MAGIC, &rec)?;
    Ok((rec, budget))
}
fn validate_completed_validation_workspace(path: &Path) -> Result<()> {
    directory(path)?;
    let entries = fs::read_dir(path)?.collect::<std::io::Result<Vec<_>>>()?;
    ensure(
        entries.len() == 1 && entries[0].file_name() == "lease",
        "unknown or active private admission workspace; preserving run",
    )?;
    let lease = path.join("lease");
    regular(&lease, 128)?;
    ensure(fs::read(lease)? == VALIDATION_LEASE, "private admission workspace lease marker differs")
}
