//! Once-per-producer pre-dispatch commitment; never authorizes an episode.
use super::*;

pub(super) const INITIALIZATION: &str = "resident-initialization.bin";
pub(super) const INITIALIZATION_NEXT: &str = "resident-initialization.next";
const MAGIC: &[u8; 16] = b"ALIFE-RES-INI-1\n";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Initialization {
    schema: u16,
    kind: String,
    store: PathBuf,
    baseline_sha256: String,
    request_sha256: String,
    request: ResidentSerialRequest,
    pid: u32,
}

pub(super) fn initialization_pending(store: &Path) -> Result<bool> {
    Ok(entry_present(&store.join(INITIALIZATION))? || entry_present(&store.join(INITIALIZATION_NEXT))?)
}

pub(super) fn commit(store: &Path, base_sha: &str, req: &ResidentSerialRequest) -> Result<Vec<u8>> {
    let bytes = envelope(
        MAGIC,
        &Initialization {
            schema: 1,
            kind: "native-resident-initialization-v1".into(),
            store: store.to_path_buf(),
            baseline_sha256: base_sha.into(),
            request_sha256: hash(&serde_json::to_vec(req)?),
            request: req.clone(),
            pid: std::process::id(),
        },
    )?;
    ensure(
        (bytes.len() as u64).saturating_mul(2) <= req.max_temporary_bytes,
        "resident initialization staging exceeds temporary allowance",
    )?;
    let pending = store.join(INITIALIZATION_NEXT);
    write_new(&pending, &bytes)?;
    replace(&pending, &store.join(INITIALIZATION))?;
    Ok(bytes)
}

fn incomplete_stage(b: &[u8]) -> bool {
    if b.len() < MAGIC.len() {
        return MAGIC.starts_with(b);
    }
    if &b[..16] != MAGIC {
        return false;
    }
    if b.len() < 24 {
        return true;
    }
    let len = u64::from_le_bytes(b[16..24].try_into().expect("eight bytes"));
    len > 0 && len <= MAX_METADATA as u64 && (b.len() as u64) < 56 + len
}

fn report(store: &Path, digest: &str, bound: bool) -> Value {
    json!({"kind":"resident-initialization-aborted-v1","initialization_aborted":true,"cleanup_completed":true,
        "already_published_current":true,"candidate":store.join("current.alife-checkpoint"),"candidate_sha256":digest,
        "canonical_current_modified":false,"initialization_binding_verified":bound,"dispatched_worlds":0,
        "seeds_consumed":0,"new_request_allocation_committed":false,"temporary_budget":null,"neural_execution":false})
}

pub(super) fn abort(store: &Path) -> Result<Value> {
    ensure(!retirement_pending(store)?, "initialization and retirement commitments conflict")?;
    let (current, base_bytes, base_hash) = read_current_bytes(store)?;
    let (marker, pending, run) = (store.join(INITIALIZATION), store.join(INITIALIZATION_NEXT), store.join(".run"));
    let (committed, run_exists) = (entry_present(&marker)?, entry_present(&run)?);
    if !committed {
        ensure(!run_exists, "uncommitted initialization cannot own any resident run")?;
        regular(&pending, MAX_META_ENV)?;
        if incomplete_stage(&fs::read(&pending)?) {
            st::remove_file(&pending)?;
            sync_directory(store)?;
            return Ok(report(store, &base_hash, false));
        }
    }
    let src = if committed { &marker } else { &pending };
    let rec: Initialization = read_metadata(src, MAGIC)?;
    ensure(
        rec.schema == 1
            && rec.kind == "native-resident-initialization-v1"
            && rec.store == store
            && rec.baseline_sha256 == base_hash
            && rec.request_sha256 == hash(&serde_json::to_vec(&rec.request)?)
            && rec.pid != 0,
        "resident initialization/current/request binding changed",
    )?;
    validate_request(&rec.request, rec.request.collection_cutoff_unix_seconds.saturating_sub(1))?;
    let bytes = envelope(MAGIC, &rec)?;
    ensure(fs::read(src)? == bytes, "initialization commitment is not the exact native encoding")?;
    let pend_len = if committed {
        check_staged_prefix(&pending, &bytes, "conflicting initialization staging; preserving evidence")?
    } else {
        0
    };
    let outside = bytes.len() as u64 + pend_len;
    ensure(outside <= rec.request.max_temporary_bytes, "initialization metadata exceeds temporary allowance")?;
    let budget = if run_exists {
        directory(&run)?;
        Some(st::OutputBudget::register(&run, rec.request.max_temporary_bytes)?)
    } else {
        None
    };
    let _cap = budget.as_ref().map(|b| b.reserve(outside)).transpose()?;
    if run_exists {
        validate_startup_tree(&run, &rec, &base_bytes)?;
        st::remove_dir_all(&run)?;
        sync_directory(store)?;
    }
    ensure(hash_file(&current)? == base_hash, "Current changed during initialization abort; commitment retained")?;
    if entry_present(&pending)? {
        st::remove_file(&pending)?;
    }
    if committed {
        st::remove_file(&marker)?;
    }
    sync_directory(store)?;
    Ok(report(store, &base_hash, true))
}

fn validate_startup_tree(run: &Path, rec: &Initialization, base_bytes: &[u8]) -> Result<()> {
    let mut dirs = BTreeSet::from([
        PathBuf::from(VALIDATION_DIR),
        PathBuf::from(VALIDATION_DIR).join("work"),
        PathBuf::from(VALIDATION_DIR).join("work/world-assets"),
    ]);
    let owner = json!({"schema":1,"kind":"native-resident-serial-run-v1","pid":rec.pid,"baseline_sha256":rec.baseline_sha256,"request_sha256":rec.request_sha256});
    let mut expected = BTreeMap::from([
        (PathBuf::from("run.json"), serde_json::to_vec(&owner)?),
        (PathBuf::from(VALIDATION_DIR).join("lease"), VALIDATION_LEASE.to_vec()),
    ]);
    if let Ok(base) = alife_training::CurrentTrainingCheckpointV1::decode(base_bytes) {
        if let Ok(seeds) = seeds_after(&base.seeds, &rec.request, 0) {
            let wal = SeedWal {
                schema: 1,
                baseline_sha256: rec.baseline_sha256.clone(),
                request_sha256: rec.request_sha256.clone(),
                dispatched: 0,
                seeds,
            };
            if let Ok(w) = envelope(WAL_MAGIC, &wal) {
                for n in ["seed-wal.bin", "seed-wal.next"] {
                    expected.insert(PathBuf::from(n), w.clone());
                }
            }
            let man = Manifest {
                schema: 1,
                baseline_sha256: rec.baseline_sha256.clone(),
                request_sha256: rec.request_sha256.clone(),
                request: rec.request.clone(),
                snapshot: None,
                previous_snapshot: None,
            };
            if let Ok(f) = envelope(MAN_MAGIC, &man) {
                for n in ["resident-frontier.bin", "resident-frontier.next"] {
                    expected.insert(PathBuf::from(n), f.clone());
                }
            }
        }
        if let Some(life) = &base.life {
            add_life_expected(life, &PathBuf::from(VALIDATION_DIR).join("work"), &mut expected, &mut dirs, false)?;
        }
    }
    validate_expected_tree(run, run, &expected, &dirs)
}
