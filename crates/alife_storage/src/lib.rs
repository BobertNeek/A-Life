//! Staging directories and optional process-local logical-byte quotas for exclusively owned output trees.
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, OnceLock, Weak,
    },
};

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static REGISTRY: OnceLock<Mutex<Vec<Weak<Inner>>>> = OnceLock::new();

/// An exclusively created staging tree. Drop releases any quota charged
/// for its contents. Never point this guard at an existing directory.
#[derive(Debug)]
pub struct TemporaryDirectory(PathBuf);

impl TemporaryDirectory {
    pub fn new() -> io::Result<Self> {
        Self::new_in(&std::env::temp_dir())
    }

    /// Create beside the intended output when publication requires an atomic rename.
    pub fn new_in(parent: &Path) -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let parent = std::path::absolute(parent)?;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        loop {
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".alife-staging-{}-{now}-{seq}", std::process::id()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone)]
pub struct OutputBudget(Arc<Inner>);
impl PartialEq for OutputBudget {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for OutputBudget {}

#[derive(Debug)]
struct Inner {
    root: PathBuf,
    limit: u64,
    state: Mutex<State>,
}
impl Drop for Inner {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, Ordering::Release);
    }
}

#[derive(Debug, Clone)]
struct Entry {
    bytes: u64,
    writers: usize,
    immutable: bool,
}
#[derive(Debug, Default)]
struct State {
    entries: BTreeMap<PathBuf, Entry>,
    used: u64,
    held: u64,
    high_water: u64,
    poisoned: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetUsage {
    pub limit: u64,
    pub used: u64,
    pub reserved: u64,
    pub high_water: u64,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn exhausted() -> io::Error {
    io::Error::new(io::ErrorKind::StorageFull, "aggregate temporary output budget exhausted before write")
}
fn lock<T>(m: &Mutex<T>) -> io::Result<MutexGuard<'_, T>> {
    m.lock().map_err(|_| invalid("output-budget mutex poisoned"))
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

fn resolved(path: &Path) -> io::Result<PathBuf> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir()?.join(path) };
    let (mut pending, mut at) = (Vec::new(), abs.as_path());
    loop {
        match fs::symlink_metadata(at) {
            Ok(_) => {
                let mut val = fs::canonicalize(at)?;
                for part in pending.iter().rev() {
                    val.push(part);
                }
                return Ok(val);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                pending.push(
                    at.file_name().ok_or_else(|| invalid("output path lacks an existing prefix"))?.to_os_string(),
                );
                at = at.parent().ok_or_else(|| invalid("output path lacks a parent"))?;
            }
            Err(e) => return Err(e),
        }
    }
}

fn scan(root: &Path, entries: &mut BTreeMap<PathBuf, Entry>) -> io::Result<u64> {
    let mut total = 0_u64;
    for item in fs::read_dir(root)? {
        let path = item?.path();
        let m = fs::symlink_metadata(&path)?;
        if reparse(&m) {
            return Err(invalid("output-budget tree contains a reparse point"));
        }
        let bytes = if m.is_dir() {
            scan(&path, entries)?
        } else if m.is_file() {
            entries.insert(fs::canonicalize(&path)?, Entry { bytes: m.len(), writers: 0, immutable: true });
            m.len()
        } else {
            return Err(invalid("output-budget tree contains a special file"));
        };
        total = total.checked_add(bytes).ok_or_else(|| invalid("output byte count overflow"))?;
    }
    Ok(total)
}

impl OutputBudget {
    pub fn register(root: impl AsRef<Path>, limit: u64) -> io::Result<Self> {
        if limit == 0 {
            return Err(exhausted());
        }
        let m = fs::symlink_metadata(root.as_ref())?;
        if !m.is_dir() || reparse(&m) {
            return Err(invalid("output budget requires an owned regular directory"));
        }
        let root = fs::canonicalize(root)?;
        let mut reg = lock(REGISTRY.get_or_init(|| Mutex::new(Vec::new())))?;
        reg.retain(|old| old.strong_count() != 0);
        if reg.iter().filter_map(Weak::upgrade).any(|o| root.starts_with(&o.root) || o.root.starts_with(&root)) {
            return Err(invalid("overlapping output budgets"));
        }
        let mut state = State::default();
        state.used = scan(&root, &mut state.entries)?;
        state.high_water = state.used;
        if state.used > limit {
            return Err(exhausted());
        }
        ACTIVE.fetch_add(1, Ordering::Release);
        let value = Self(Arc::new(Inner { root, limit, state: Mutex::new(state) }));
        reg.push(Arc::downgrade(&value.0));
        Ok(value)
    }

    pub fn usage(&self) -> io::Result<BudgetUsage> {
        let s = lock(&self.0.state)?;
        Ok(BudgetUsage { limit: self.0.limit, used: s.used, reserved: s.held, high_water: s.high_water })
    }

    pub fn root(&self) -> &Path {
        &self.0.root
    }

    pub fn reserve(&self, bytes: u64) -> io::Result<Reservation> {
        let mut s = lock(&self.0.state)?;
        self.check(&s, bytes)?;
        s.held = s.held.checked_add(bytes).ok_or_else(exhausted)?;
        Ok(Reservation { budget: self.clone(), bytes })
    }

    fn check(&self, s: &State, additional: u64) -> io::Result<()> {
        if s.poisoned {
            return Err(invalid("output accounting failed; refusing further writes"));
        }
        if s.used.checked_add(s.held).and_then(|n| n.checked_add(additional)).is_none_or(|n| n > self.0.limit) {
            return Err(exhausted());
        }
        Ok(())
    }

    fn writable(&self, path: &Path) -> io::Result<()> {
        let key = resolved(path)?;
        let s = lock(&self.0.state)?;
        self.check(&s, 0)?;
        if s.entries.get(&key).is_some_and(|e| e.immutable) {
            return Err(invalid("budgeted immutable file requires staged replacement"));
        }
        if s.entries.get(&key).is_some_and(|e| e.writers != 0) {
            return Err(invalid("output already has an active writer"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Reservation {
    budget: OutputBudget,
    bytes: u64,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if let Ok(mut s) = self.budget.0.state.lock() {
            s.held = s.held.saturating_sub(self.bytes);
        }
    }
}

pub fn budget_for(path: impl AsRef<Path>) -> io::Result<Option<OutputBudget>> {
    if ACTIVE.load(Ordering::Acquire) == 0 {
        return Ok(None);
    }
    let path = path.as_ref();
    let key = resolved(path)?;
    let reg = lock(REGISTRY.get_or_init(|| Mutex::new(Vec::new())))?;
    for inner in reg.iter().filter_map(Weak::upgrade) {
        let belongs = key.starts_with(&inner.root)
            || path.ancestors().any(|p| fs::canonicalize(p).is_ok_and(|p| p == inner.root));
        if belongs {
            let m = fs::symlink_metadata(&inner.root)?;
            if reparse(&m) || !m.is_dir() || fs::canonicalize(&inner.root)? != inner.root {
                return Err(invalid("registered output root changed"));
            }
            let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir()?.join(path) };
            if abs.ancestors().any(|a| fs::symlink_metadata(a).is_ok_and(|m| reparse(&m))) {
                return Err(invalid("budgeted output aliases are refused"));
            }
            if !key.starts_with(&inner.root) {
                return Err(invalid("output escaped its registered root"));
            }
            return Ok(Some(OutputBudget(inner)));
        }
    }
    Ok(None)
}

pub struct BudgetWriter<W> {
    inner: W,
    budget: Option<OutputBudget>,
    path: PathBuf,
    position: u64,
    append: bool,
}

/// Wrap a non-append handle. Append handles must use `append_writer`, because
/// seeking an OS append handle does not change where its next write lands.
/// ```compile_fail
/// let file = std::fs::File::create("not-executed").unwrap();
/// let buffered = std::io::BufWriter::new(file);
/// let _ = alife_storage::writer("not-executed", buffered);
/// ```
pub fn writer(path: impl AsRef<Path>, inner: File) -> io::Result<BudgetWriter<File>> {
    writer_inner(path, inner)
}

fn writer_inner<W: Write + Seek>(path: impl AsRef<Path>, mut inner: W) -> io::Result<BudgetWriter<W>> {
    let budget = budget_for(path.as_ref())?;
    let (mut key, mut position) = (path.as_ref().to_path_buf(), 0);
    if let Some(b) = &budget {
        key = resolved(path.as_ref())?;
        b.writable(&key)?;
        let m = fs::metadata(&key)?;
        if !m.is_file() {
            return Err(invalid("budgeted writer is not a file"));
        }
        position = inner.stream_position()?;
        let mut s = lock(&b.0.state)?;
        b.check(&s, 0)?;
        if s.entries.get(&key).is_some_and(|e| e.immutable || e.writers != 0) {
            return Err(invalid("output already has an active or immutable writer"));
        }
        if let Some(old) = s.entries.get(&key) {
            if m.len() > old.bytes {
                return Err(invalid("file grew outside output accounting"));
            }
            s.used -= old.bytes - m.len();
        } else if m.len() != 0 {
            return Err(invalid("unaccounted nonempty output file"));
        }
        let e = s.entries.entry(key.clone()).or_insert(Entry { bytes: 0, writers: 0, immutable: false });
        e.bytes = m.len();
        e.writers += 1;
    }
    Ok(BudgetWriter { inner, budget, path: key, position, append: false })
}

pub fn append_writer(path: impl AsRef<Path>, inner: File) -> io::Result<BudgetWriter<File>> {
    let mut w = writer_inner(path, inner)?;
    w.append = true;
    Ok(w)
}

impl<W> BudgetWriter<W> {
    pub fn get_ref(&self) -> &W {
        &self.inner
    }
}
impl BudgetWriter<File> {
    pub fn sync_all(&self) -> io::Result<()> {
        self.inner.sync_all()
    }
    pub fn metadata(&self) -> io::Result<fs::Metadata> {
        self.inner.metadata()
    }
}
impl<W> Drop for BudgetWriter<W> {
    fn drop(&mut self) {
        if let Some(b) = &self.budget {
            if let Ok(mut s) = b.0.state.lock() {
                if let Some(e) = s.entries.get_mut(&self.path) {
                    e.writers = e.writers.saturating_sub(1);
                }
            }
        }
    }
}
impl<W: Write + Seek> Write for BudgetWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Some(b) = &self.budget else { return self.inner.write(buf) };
        let mut s = lock(&b.0.state)?;
        let old = s.entries.get(&self.path).ok_or_else(|| invalid("output file accounting missing"))?.bytes;
        let end = self.position.checked_add(buf.len() as u64).ok_or_else(exhausted)?;
        let growth = if self.append { buf.len() as u64 } else { end.saturating_sub(old) };
        b.check(&s, growth)?;
        s.used += growth;
        s.high_water = s.high_water.max(s.used);
        let result = self.inner.write(buf);
        let actual = match fs::metadata(&self.path) {
            Ok(m) if m.len() <= old + growth => m.len(),
            _ => {
                s.poisoned = true;
                old + growth
            }
        };
        match self.inner.stream_position() {
            Ok(p) => self.position = p,
            Err(_) => s.poisoned = true,
        }
        s.used = s.used - (old + growth) + actual;
        s.entries.get_mut(&self.path).expect("entry held under lock").bytes = actual;
        if s.poisoned {
            return Err(invalid("output accounting could not verify write"));
        }
        result
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
impl<W: Seek> Seek for BudgetWriter<W> {
    fn seek(&mut self, p: SeekFrom) -> io::Result<u64> {
        let next = self.inner.seek(p)?;
        self.position = next;
        Ok(next)
    }
}

/// Optional process-local receipts for a caller's private output tree. Receipt
/// collection never enumerates, deletes or changes the result of an IO operation.
#[cfg(feature = "write-receipts")]
pub mod write_receipts {
    use super::*;

    type Notify = dyn Fn(&Path, &File, &[u8]) + Send + Sync;
    static CURRENT: OnceLock<Mutex<Weak<Subscription>>> = OnceLock::new();

    pub struct Subscription {
        root: PathBuf,
        notify: Box<Notify>,
    }

    /// Only one exclusive writer may subscribe. Dropping the returned handle
    /// stops observation, including on early return from the owning run.
    pub fn subscribe(
        root: PathBuf,
        notify: impl Fn(&Path, &File, &[u8]) + Send + Sync + 'static,
    ) -> Option<Arc<Subscription>> {
        let mut slot = CURRENT.get_or_init(|| Mutex::new(Weak::new())).lock().ok()?;
        if slot.upgrade().is_some() || !root.is_absolute() {
            return None;
        }
        let subscription = Arc::new(Subscription { root, notify: Box::new(notify) });
        *slot = Arc::downgrade(&subscription);
        Some(subscription)
    }

    pub(super) fn record(path: &Path, file: &File, bytes: &[u8]) {
        let Some(s) = CURRENT.get().and_then(|m| m.lock().ok()?.upgrade()) else {
            return;
        };
        if let Ok(relative) = path.strip_prefix(&s.root) {
            (s.notify)(relative, file, bytes);
        }
    }
}

/// Separate registration and positioning from a single write, so callers
/// can tell a setup failure from an error while writing the payload.
/// Dropping the operation without calling it releases the writer.
pub fn prepare_write_all<'a>(
    path: &'a Path,
    file: &'a mut File,
) -> io::Result<impl FnOnce(&[u8]) -> io::Result<()> + 'a> {
    let handle = &*file;
    let mut writer = writer_inner(path, handle)?;
    Ok(move |bytes: &[u8]| {
        writer.write_all(bytes)?;
        drop(writer);
        #[cfg(feature = "write-receipts")]
        write_receipts::record(path, handle, bytes);
        Ok(())
    })
}

pub fn write_all(path: impl AsRef<Path>, file: &mut File, bytes: &[u8]) -> io::Result<()> {
    prepare_write_all(path.as_ref(), file)?(bytes)
}

fn create_for_len(path: &Path, expected_len: u64) -> io::Result<BudgetWriter<File>> {
    let Some(b) = budget_for(path)? else { return writer(path, File::create(path)?) };
    let key = resolved(path)?;
    let mut s = lock(&b.0.state)?;
    if s.entries.get(&key).is_some_and(|e| e.immutable || e.writers != 0) {
        return Err(invalid("cannot truncate immutable or active output"));
    }
    match fs::symlink_metadata(&key) {
        Ok(m) => {
            if reparse(&m) || !m.is_file() {
                return Err(invalid("cannot truncate non-regular output"));
            }
            if s.entries.get(&key).is_none_or(|e| e.bytes != m.len()) && m.len() != 0 {
                return Err(invalid("cannot truncate unaccounted output"));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    let prior = s.entries.get(&key).map_or(0, |e| e.bytes);
    b.check(&s, expected_len.saturating_sub(prior))?;
    let file = File::create(path)?;
    if let Some(old) = s.entries.remove(&key) {
        s.used -= old.bytes;
    }
    s.entries.insert(key.clone(), Entry { bytes: 0, writers: 1, immutable: false });
    drop(s);
    Ok(BudgetWriter { inner: file, budget: Some(b), path: key, position: 0, append: false })
}

pub fn write(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> io::Result<()> {
    let bytes = bytes.as_ref();
    create_for_len(path.as_ref(), bytes.len() as u64)?.write_all(bytes)
}

pub fn copy(source: impl AsRef<Path>, destination: impl AsRef<Path>) -> io::Result<u64> {
    if budget_for(destination.as_ref())?.is_none() {
        return fs::copy(source, destination);
    }
    if resolved(source.as_ref())? == resolved(destination.as_ref())? {
        return Err(invalid("output copy would overwrite its source"));
    }
    let mut input = File::open(source.as_ref())?;
    let meta = input.metadata()?;
    let perms = meta.permissions();
    let mut output = create_for_len(destination.as_ref(), meta.len())?;
    let count = io::copy(&mut input, &mut output)?;
    output.flush()?;
    drop(output);
    fs::set_permissions(destination, perms)?;
    Ok(count)
}

pub fn hard_link(source: impl AsRef<Path>, destination: impl AsRef<Path>) -> io::Result<()> {
    let (source, destination) = (source.as_ref(), destination.as_ref());
    let Some(b) = budget_for(destination)? else { return fs::hard_link(source, destination) };
    if budget_for(source)?.as_ref() != Some(&b) {
        return Err(invalid("cross-budget hard link refused; copy instead"));
    }
    let (src, dst, bytes) = (resolved(source)?, resolved(destination)?, fs::metadata(source)?.len());
    let mut s = lock(&b.0.state)?;
    match fs::symlink_metadata(&dst) {
        Ok(_) => return fs::hard_link(source, destination),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    b.check(&s, bytes)?;
    if s.entries.get(&src).is_none_or(|e| e.bytes != bytes) {
        return Err(invalid("unaccounted hard-link source"));
    }
    if s.entries.get(&src).is_some_and(|e| e.writers != 0) {
        return Err(invalid("cannot publish a file with an active writer"));
    }
    fs::hard_link(source, destination)?;
    s.used += bytes;
    s.high_water = s.high_water.max(s.used);
    if let Some(e) = s.entries.get_mut(&src) {
        e.immutable = true;
    }
    s.entries.insert(dst, Entry { bytes, writers: 0, immutable: true });
    Ok(())
}

pub fn replace_with(source: &Path, destination: &Path, replace: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    let (a, b) = (budget_for(source)?, budget_for(destination)?);
    let Some(b) = b else {
        return if a.is_some() { Err(invalid("cross-budget rename refused")) } else { replace() };
    };
    if a.as_ref() != Some(&b) {
        return Err(invalid("cross-budget rename refused"));
    }
    let (src, dst) = (resolved(source)?, resolved(destination)?);
    let mut s = lock(&b.0.state)?;
    b.check(&s, 0)?;
    verify_accounted_tree(&src, &s)?;
    match fs::symlink_metadata(&dst) {
        Ok(_) => verify_accounted_tree(&dst, &s)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    let moved: Vec<_> =
        s.entries.iter().filter(|(p, _)| p.starts_with(&src)).map(|(p, e)| (p.clone(), e.clone())).collect();
    if moved.iter().any(|(_, e)| e.writers != 0) {
        return Err(invalid("cannot rename an active output writer"));
    }
    if s.entries.iter().any(|(p, e)| p.starts_with(&dst) && e.writers != 0) {
        return Err(invalid("cannot replace an active destination writer"));
    }
    replace()?;
    match fs::symlink_metadata(&src) {
        Ok(_) => {
            if let (Ok(actual_dst), Ok(actual_src)) = (fs::canonicalize(destination), fs::canonicalize(source)) {
                if actual_dst != src
                    && actual_src == actual_dst
                    && actual_dst.starts_with(&b.0.root)
                    && fs::symlink_metadata(destination).is_ok_and(|m| !reparse(&m))
                {
                    for (p, mut e) in moved {
                        s.entries.remove(&p);
                        e.immutable = true;
                        s.entries.insert(
                            actual_dst.join(p.strip_prefix(&src).map_err(|_| invalid("rename prefix changed"))?),
                            e,
                        );
                    }
                    return Ok(());
                }
            }
            if verify_accounted_tree(&src, &s).is_err() || verify_accounted_tree(&dst, &s).is_err() {
                s.poisoned = true;
                return Err(invalid("atomic replacement left an unaccounted output shape"));
            }
            return Ok(());
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => {
            s.poisoned = true;
            return Err(e);
        }
    }
    let landed = match fs::symlink_metadata(destination) {
        Ok(m) if !reparse(&m) => match fs::canonicalize(destination) {
            Ok(path) if path.starts_with(&b.0.root) => path,
            Ok(_) => {
                s.poisoned = true;
                return Err(invalid("atomic replacement escaped its registered root"));
            }
            Err(e) => {
                s.poisoned = true;
                return Err(e);
            }
        },
        Ok(_) => {
            s.poisoned = true;
            return Err(invalid("atomic replacement left a reparse point"));
        }
        Err(e) => {
            s.poisoned = true;
            return Err(e);
        }
    };
    let removed: Vec<_> = s
        .entries
        .keys()
        .filter(|p| (p.starts_with(&dst) || p.starts_with(&landed)) && !p.starts_with(&src))
        .cloned()
        .collect();
    for p in removed {
        if let Some(e) = s.entries.remove(&p) {
            s.used -= e.bytes;
        }
    }
    for (p, mut e) in moved {
        s.entries.remove(&p);
        e.immutable = true;
        s.entries.insert(landed.join(p.strip_prefix(&src).map_err(|_| invalid("rename prefix changed"))?), e);
    }
    Ok(())
}

fn verify_accounted_tree(path: &Path, state: &State) -> io::Result<()> {
    let m = fs::symlink_metadata(path)?;
    if reparse(&m) {
        return Err(invalid("output rename contains a reparse point"));
    }
    if m.is_dir() {
        for entry in fs::read_dir(path)? {
            verify_accounted_tree(&entry?.path(), state)?;
        }
    } else if !m.is_file() || state.entries.get(path).is_none_or(|e| e.bytes != m.len()) {
        return Err(invalid("unaccounted output rename source or destination"));
    }
    Ok(())
}

#[cfg(windows)]
fn encode_wide_path(path: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;
    let mut wide = Vec::new();
    for unit in path.as_os_str().encode_wide() {
        if unit == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "path contains interior NUL"));
        }
        wide.push(unit);
    }
    wide.push(0);
    Ok(wide)
}

#[cfg(windows)]
fn move_file_ex_durable(source: &Path, destination: &Path, replace_existing: bool) -> io::Result<()> {
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let src = encode_wide_path(source)?;
    let dst = encode_wide_path(destination)?;
    let flags =
        if replace_existing { MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH } else { MOVEFILE_WRITE_THROUGH };
    // SAFETY: owned NUL-terminated UTF-16 buffers stay live for the duration of MoveFileExW.
    if unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), flags) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(unix)]
fn sync_parent_directory(parent: &Path) -> io::Result<()> {
    File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent_directory(_parent: &Path) -> io::Result<()> {
    Ok(())
}

fn atomic_parent(destination: &Path) -> io::Result<&Path> {
    if destination.file_name().is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "atomic destination requires a file name"));
    }
    Ok(destination.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or_else(|| Path::new(".")))
}

fn create_atomic_stage(parent: &Path, destination: &Path) -> io::Result<(PathBuf, File)> {
    static NEXT_ATOMIC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw_name = destination.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let leaf: String =
        raw_name.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')).take(48).collect();
    let leaf = if leaf.is_empty() { "file" } else { leaf.as_str() };
    let pid = std::process::id();
    loop {
        let seq = NEXT_ATOMIC.fetch_add(1, Ordering::Relaxed);
        let staged = parent.join(format!(".{leaf}.alife-atomic-{pid}-{seq}.tmp"));
        match fs::OpenOptions::new().write(true).create_new(true).open(&staged) {
            Ok(file) => return Ok((staged, file)),
            // A prior process with a reused PID may have left a stale sibling;
            // keep it intact and allocate a fresh staging file.
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

fn stage_synced_file(parent: &Path, destination: &Path, bytes: &[u8]) -> io::Result<PathBuf> {
    let (staged, mut file) = create_atomic_stage(parent, destination)?;
    let staged_result = (|| -> io::Result<()> {
        write_all(&staged, &mut file, bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    // Close the staging handle before replacing or removing on Windows.
    drop(file);
    if let Err(error) = staged_result {
        let _ = remove_file(&staged);
        return Err(error);
    }
    Ok(staged)
}

/// Stage, fsync, and atomically replace `destination`, preserving any prior
/// contents if writing or replacement fails.
pub fn write_atomic(destination: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> io::Result<()> {
    let destination = destination.as_ref();
    let parent = atomic_parent(destination)?;
    let _ = budget_for(destination)?;
    let staged = stage_synced_file(parent, destination, bytes.as_ref())?;
    let replace_result = {
        #[cfg(windows)]
        {
            const ERROR_SHARING_VIOLATION: i32 = 32;
            const RETRY_DELAYS_MS: [u64; 5] = [1, 2, 4, 8, 16];
            let mut attempt = 0usize;
            loop {
                match replace_with(&staged, destination, || move_file_ex_durable(&staged, destination, true)) {
                    Ok(()) => break Ok(()),
                    Err(e) if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) && attempt < RETRY_DELAYS_MS.len() => {
                        std::thread::sleep(std::time::Duration::from_millis(RETRY_DELAYS_MS[attempt]));
                        attempt += 1;
                    }
                    Err(e) => break Err(e),
                }
            }
        }
        #[cfg(not(windows))]
        {
            rename(&staged, destination)
        }
    };
    if let Err(error) = replace_result {
        let _ = remove_file(&staged);
        return Err(error);
    }
    // The replacement is already published; never delete `destination` if
    // parent directory syncing fails afterwards.
    sync_parent_directory(parent)?;
    Ok(())
}

/// Stage, fsync, and atomically publish `destination` only if it does not
/// already exist. Fails with `AlreadyExists` without overwriting existing
/// files and never leaves a truncated file at `destination` on error.
pub fn write_new_atomic(destination: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> io::Result<()> {
    let destination = destination.as_ref();
    let parent = atomic_parent(destination)?;
    let _ = budget_for(destination)?;
    match fs::symlink_metadata(destination) {
        Ok(_) => return Err(io::Error::new(io::ErrorKind::AlreadyExists, "atomic destination already exists")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    let staged = stage_synced_file(parent, destination, bytes.as_ref())?;
    #[cfg(windows)]
    {
        if let Err(error) = replace_with(&staged, destination, || move_file_ex_durable(&staged, destination, false)) {
            let _ = remove_file(&staged);
            return Err(error);
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        if let Err(error) = hard_link(&staged, destination) {
            let _ = remove_file(&staged);
            return Err(error);
        }
        remove_file(&staged)?;
        sync_parent_directory(parent)?;
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = remove_file(&staged);
        Err(io::Error::new(io::ErrorKind::Unsupported, "atomic exclusive publication unsupported"))
    }
}

pub fn rename(source: impl AsRef<Path>, destination: impl AsRef<Path>) -> io::Result<()> {
    let (a, b) = (source.as_ref(), destination.as_ref());
    replace_with(a, b, || {
        #[cfg(windows)]
        {
            let meta = fs::symlink_metadata(a)?;
            if meta.is_file() && !reparse(&meta) {
                return move_file_ex_durable(a, b, true);
            }
        }
        fs::rename(a, b)
    })
}

pub fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    let Some(b) = budget_for(path)? else { return fs::remove_file(path) };
    let key = resolved(path)?;
    let mut s = lock(&b.0.state)?;
    if s.entries.get(&key).is_some_and(|e| e.writers != 0) {
        return Err(invalid("cannot remove an active output writer"));
    }
    fs::remove_file(path)?;
    if let Some(e) = s.entries.remove(&key) {
        s.used -= e.bytes;
    }
    Ok(())
}

pub fn remove_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    let Some(b) = budget_for(path)? else { return fs::remove_dir_all(path) };
    let key = resolved(path)?;
    let mut s = lock(&b.0.state)?;
    let names: Vec<_> = s.entries.keys().filter(|p| p.starts_with(&key)).cloned().collect();
    if names.iter().any(|p| s.entries[p].writers != 0) {
        return Err(invalid("cannot remove an active output writer"));
    }
    let result = fs::remove_dir_all(path);
    for p in names {
        match fs::symlink_metadata(&p) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(e) = s.entries.remove(&p) {
                    s.used -= e.bytes;
                }
            }
            Ok(m) if m.is_file() && !reparse(&m) && m.len() == s.entries[&p].bytes => (),
            _ => s.poisoned = true,
        }
    }
    result
}

#[cfg(test)]
mod tests;
