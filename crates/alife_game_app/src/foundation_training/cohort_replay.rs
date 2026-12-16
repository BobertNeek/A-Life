//! One durable replay cohort. Pending collection is never a usable handoff.
use super::*;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

const PENDING: &str = "cohort-replay.pending";
const SEALED: &str = "cohort-replay.bundle";
const MAGIC: &[u8; 8] = b"ALCOH001";
const FOOTER_BYTES: u64 = 48;
const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RECORDS: usize = 50 * 2049;

fn chk(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationCohortReplayLocation {
    pub offset: u64,
    pub organism_id: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Index {
    schema: u16,
    source: ReplaySrc,
    records: Vec<RecRef>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FoundationCohortReplayCommit {
    pub records: usize,
    pub encoded_record_bytes: u64,
    pub bundle_bytes: u64,
    pub index_blake3: String,
    pub data_sync_calls: u64,
    pub durable_cohort_commits: u64,
}

pub(crate) struct CohortReplayWriter {
    root: PathBuf,
    file: BufWriter<alife_storage::BudgetWriter<File>>,
    index: Index,
    bytes: u64,
    poisoned: bool,
}

impl CohortReplayWriter {
    pub(crate) fn new(root: &Path, source: ReplaySrc) -> Result<Self> {
        std::fs::create_dir_all(root)?;
        sync_directory_ancestry(root)?;
        chk(!root.join(SEALED).exists(), "replay cohort is already sealed")?;
        let p = root.join(PENDING);
        let f = File::options().write(true).create_new(true).open(&p)?;
        Ok(Self {
            root: root.to_owned(),
            file: BufWriter::with_capacity(256 * 1024, alife_storage::writer(p, f)?),
            index: Index { schema: 1, source, records: Vec::new() },
            bytes: 0,
            poisoned: false,
        })
    }

    pub(super) fn append(&mut self, r: &Rec) -> Result<(RecRef, u64)> {
        chk(r.source == self.index.source, "cohort replay source changed")?;
        chk(!self.poisoned && self.index.records.len() < MAX_RECORDS, "invalid or exhausted pending replay cohort")?;
        self.poisoned = true;
        let (bytes, digest, raw) = encode_replay_record(&mut self.file, r)?;
        chk(bytes > 0 && bytes <= FOUNDATION_REPLAY_RECORD_LIMIT_BYTES, "invalid encoded cohort row size")?;
        let cohort = Some(FoundationCohortReplayLocation { offset: self.bytes, organism_id: r.organism_id });
        let rf = RecRef {
            record_index: r.record_index,
            segment: r.segment,
            tick: r.tick,
            encoded_bytes: bytes,
            digest,
            cohort,
        };
        self.bytes = self.bytes.checked_add(bytes).ok_or_else(invalid)?;
        self.index.records.push(rf.clone());
        self.poisoned = false;
        Ok((rf, raw))
    }

    pub(crate) fn poison(&mut self) {
        self.poisoned = true;
    }

    pub(crate) fn seal(mut self) -> Result<FoundationCohortReplayCommit> {
        chk(!self.poisoned, "cannot seal a torn replay cohort")?;
        validate_index(&self.index, self.bytes)?;
        let idx = serde_json::to_vec(&self.index)?;
        chk(idx.len() as u64 <= MAX_INDEX_BYTES, "replay cohort index exceeds limit")?;
        let d = blake3::hash(&idx);
        self.file.write_all(&idx)?;
        self.file.write_all(MAGIC)?;
        self.file.write_all(&(idx.len() as u64).to_le_bytes())?;
        self.file.write_all(d.as_bytes())?;
        self.file.flush()?;
        self.file.get_ref().sync_all()?;
        let bundle_bytes = self.file.get_ref().metadata()?.len();
        drop(self.file);
        publish_new(&self.root.join(PENDING), &self.root.join(SEALED))?;
        Ok(FoundationCohortReplayCommit {
            records: self.index.records.len(),
            encoded_record_bytes: self.bytes,
            bundle_bytes,
            index_blake3: d.to_hex().to_string(),
            data_sync_calls: 1,
            durable_cohort_commits: 1,
        })
    }
}

fn validate_index(idx: &Index, data_bytes: u64) -> Result<()> {
    let ok = idx.schema == 1 && !idx.records.is_empty() && idx.records.len() <= MAX_RECORDS;
    chk(ok, "invalid replay cohort index inventory")?;
    let mut off = 0u64;
    let mut lives = BTreeMap::<u64, (u64, u64, u64)>::new();
    for r in &idx.records {
        let loc = r.cohort.as_ref().ok_or("cohort row lacks location")?;
        let row_ok = loc.offset == off
            && loc.organism_id != 0
            && r.encoded_bytes > 0
            && r.encoded_bytes <= FOUNDATION_REPLAY_RECORD_LIMIT_BYTES;
        chk(row_ok, "cohort row overlaps, escapes or leaves an unauthenticated gap")?;
        if let Some(&(li, lt, ls)) = lives.get(&loc.organism_id) {
            let ord = r.record_index == li.checked_add(1).ok_or_else(invalid)?
                && r.tick > lt
                && r.segment >= ls
                && (r.segment != ls || r.tick == lt + 1);
            chk(ord, "cohort crosses private replay ordering")?;
        } else {
            chk(r.record_index == 0 && r.segment == 0, "cohort life lacks its initial replay boundary")?;
        }
        lives.insert(loc.organism_id, (r.record_index, r.tick, r.segment));
        off = off.checked_add(r.encoded_bytes).ok_or_else(invalid)?;
    }
    chk(off == data_bytes, "cohort data and index sizes differ")
}

pub(crate) struct CohortReplayReader {
    file: File,
    records: BTreeMap<u64, RecRef>,
    bundle_bytes: u64,
}

impl CohortReplayReader {
    pub(crate) fn open(root: &Path, expected: &ReplaySrc) -> Result<Self> {
        let mut f = File::open(root.join(SEALED))?;
        let sz = f.metadata()?.len();
        chk(sz >= FOOTER_BYTES, "torn replay cohort footer")?;
        f.seek(SeekFrom::End(-(FOOTER_BYTES as i64)))?;
        let mut foot = [0u8; FOOTER_BYTES as usize];
        f.read_exact(&mut foot)?;
        chk(&foot[..8] == MAGIC, "replay cohort footer magic changed")?;
        let ilen = u64::from_le_bytes(foot[8..16].try_into()?);
        chk(ilen > 0 && ilen <= MAX_INDEX_BYTES && ilen <= sz - FOOTER_BYTES, "invalid replay cohort index size")?;
        let dbytes = sz - FOOTER_BYTES - ilen;
        f.seek(SeekFrom::Start(dbytes))?;
        let mut b = vec![0; ilen as usize];
        f.read_exact(&mut b)?;
        chk(blake3::hash(&b).as_bytes() == &foot[16..48], "replay cohort index digest changed")?;
        let idx: Index = serde_json::from_slice(&b)?;
        chk(&idx.source == expected, "replay cohort belongs to another frozen source")?;
        validate_index(&idx, dbytes)?;
        let records = idx.records.into_iter().map(|r| (r.cohort.as_ref().unwrap().offset, r)).collect();
        Ok(Self { file: f, records, bundle_bytes: sz })
    }

    pub(crate) fn read(&mut self, rf: &RecRef) -> Result<Vec<u8>> {
        let loc = rf.cohort.as_ref().ok_or("not a cohort replay reference")?;
        let ok = self.records.get(&loc.offset) == Some(rf) && self.file.metadata()?.len() == self.bundle_bytes;
        chk(ok, "replay reference is not in the sealed cohort")?;
        self.file.seek(SeekFrom::Start(loc.offset))?;
        read_verified_replay_bytes((&mut self.file).take(rf.encoded_bytes), rf.encoded_bytes, &rf.digest)
    }
}

#[derive(Debug, serde::Serialize)]
pub enum FoundationCohortReplayRecovery {
    Uncommitted { pending_bytes: Option<u64> },
    Committed { records: usize, bundle_bytes: u64 },
}

pub fn inspect_foundation_cohort_replay(root: &Path, expected: &ReplaySrc) -> Result<FoundationCohortReplayRecovery> {
    if !root.join(SEALED).exists() {
        let pending_bytes = match std::fs::metadata(root.join(PENDING)) {
            Ok(m) => Some(m.len()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        return Ok(FoundationCohortReplayRecovery::Uncommitted { pending_bytes });
    }
    let mut rd = CohortReplayReader::open(root, expected)?;
    let recs: Vec<_> = rd.records.values().cloned().collect();
    for rf in &recs {
        rd.read(rf)?;
    }
    Ok(FoundationCohortReplayRecovery::Committed { records: recs.len(), bundle_bytes: rd.bundle_bytes })
}

#[cfg(unix)]
fn sync_directory_ancestry(root: &Path) -> std::io::Result<()> {
    for d in std::fs::canonicalize(root)?.ancestors() {
        File::open(d)?.sync_all()?;
    }
    Ok(())
}
#[cfg(not(unix))]
fn sync_directory_ancestry(_: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(unix)]
fn publish_new(pending: &Path, sealed: &Path) -> std::io::Result<()> {
    alife_storage::hard_link(pending, sealed)?;
    alife_storage::remove_file(pending)?;
    File::open(sealed.parent().ok_or_else(|| std::io::Error::other("cohort parent missing"))?)?.sync_all()
}
#[cfg(windows)]
fn publish_new(pending: &Path, sealed: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_WRITE_THROUGH};
    let wide = |p: &Path| p.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<_>>();
    alife_storage::replace_with(pending, sealed, || {
        let (src, dst) = (wide(pending), wide(sealed));
        // SAFETY: live NUL-terminated UTF-16 buffers; omitting REPLACE_EXISTING preserves exclusive ownership.
        if unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    })
}
#[cfg(not(any(unix, windows)))]
fn publish_new(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "durable cohort publication unsupported"))
}
