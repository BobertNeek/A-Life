//! Linux ownership witnesses for private scratch writes. A single inotify
//! instance can mark thousands of inodes without holding their files open.
//! We query the marks synchronously. No decision depends on event delivery.
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{c_char, c_int, CString},
    fs::{self, File},
    io::{self, Read},
    os::fd::{AsRawFd, FromRawFd},
    path::{Path, PathBuf},
};

use super::{check, files, Result, GPU};

const IN_CLOEXEC: c_int = 0x80000;
const IN_NONBLOCK: c_int = 0x800;
const IN_DELETE_SELF: u32 = 0x400;
const IN_MASK_CREATE: u32 = 0x10000000;

unsafe extern "C" {
    fn inotify_init1(flags: c_int) -> c_int;
    fn inotify_add_watch(fd: c_int, path: *const c_char, mask: u32) -> c_int;
    fn inotify_rm_watch(fd: c_int, wd: c_int) -> c_int;
}

struct Marks {
    queue: File,
    limit: usize,
    active: BTreeSet<c_int>,
    by_path: BTreeMap<PathBuf, c_int>,
}

impl Marks {
    fn new() -> Option<Self> {
        // Leave room for other applications sharing the per-user watch quota.
        let quota = fs::read_to_string("/proc/sys/fs/inotify/max_user_watches").ok()?.trim().parse::<usize>().ok()?;
        let limit = (quota / 2).min(32_768);
        // SAFETY: these are the Linux nonblocking and close-on-exec flags.
        let fd = unsafe { inotify_init1(IN_NONBLOCK | IN_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        // SAFETY: successful initialization returns a new owned descriptor.
        let queue = unsafe { File::from_raw_fd(fd) };
        Some(Self { queue, limit, active: BTreeSet::new(), by_path: BTreeMap::new() })
    }

    fn mark(&self, file: &File, flags: u32) -> io::Result<c_int> {
        // Follow the kernel's fd link, never a possibly replaced scratch name.
        let path = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
        // SAFETY: queue, file descriptor and NUL-terminated path stay live.
        let wd = unsafe { inotify_add_watch(self.queue.as_raw_fd(), path.as_ptr(), IN_DELETE_SELF | flags) };
        if wd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(wd)
    }

    fn release(&self, wd: c_int) {
        // SAFETY: only remove marks on our private instance. The kernel may
        // already have removed the mark when its last link disappeared.
        unsafe { inotify_rm_watch(self.queue.as_raw_fd(), wd) };
        // Discard advisory DELETE_SELF/IGNORED events, including any overflow.
        let _ = (&self.queue).read(&mut [0; 1024]);
    }

    fn insert(&mut self, path: &Path, file: &File, bank: bool) -> bool {
        let reserve = if bank { (self.limit / 8).min(256) } else { 0 };
        if self.active.len() >= self.limit - reserve {
            return false;
        }
        let Ok(wd) = self.mark(file, IN_MASK_CREATE) else { return false };
        // A deleted inode may have freed its watch number while its receipt
        // is still in memory. Never let a new owner inherit that number.
        if !self.active.insert(wd) {
            self.release(wd);
            return false;
        }
        self.by_path.insert(path.to_owned(), wd);
        true
    }

    fn verify(&self, file: &File, expected: c_int) -> Result<()> {
        // EEXIST proves the open inode was already marked on this instance.
        // A new watch with a recycled number cannot pass this first step.
        match self.mark(file, IN_MASK_CREATE) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
            Ok(new) => {
                self.release(new);
                return Err("scratch inode lost its writer mark".into());
            }
        }
        // Query the same pinned file again to distinguish other marked files.
        check(self.mark(file, 0)? == expected, "scratch writer mark changed")
    }

    fn remove(&mut self, path: &Path) {
        if let Some(wd) = self.by_path.remove(path) {
            self.active.remove(&wd);
            self.release(wd);
        }
    }
}

#[derive(Default, serde::Serialize)]
pub(super) struct Usage {
    pub(super) watched: usize,
    pub(super) open_file_pins: usize,
    pub(super) bank_writes_without_proof_total: u64,
    pub(super) retained_unpinned_saves: usize,
}

pub(super) struct Pins {
    marks: Option<Marks>,
    files: BTreeMap<PathBuf, File>,
    missed: u64,
    pub(super) retained: BTreeSet<PathBuf>,
}

impl Default for Pins {
    fn default() -> Self {
        Self { marks: Marks::new(), files: BTreeMap::new(), missed: 0, retained: BTreeSet::new() }
    }
}

impl Pins {
    #[cfg(test)]
    pub(super) fn set_watch_limit(&mut self, limit: usize) {
        self.marks.as_mut().expect("this Linux test requires inotify").limit = limit;
    }

    pub(super) fn insert(&mut self, path: &Path, file: &File) -> bool {
        let bank = path.starts_with(GPU);
        if self.marks.as_mut().is_some_and(|m| m.insert(path, file, bank)) {
            return true;
        }
        if let Some(pin) = files::pin_writer(file, self.files.len(), bank) {
            self.files.insert(path.to_owned(), pin);
            return true;
        }
        if bank {
            self.missed = self.missed.saturating_add(1);
            return false;
        }
        // Retain the save and all its banks. It can never become a candidate
        // merely because more kernel resources become available later.
        self.retained.insert(path.to_owned());
        true
    }

    pub(super) fn verify(&self, path: &Path, file: &File) -> Result<()> {
        if let Some(marks) = &self.marks {
            if let Some(&wd) = marks.by_path.get(path) {
                return marks.verify(file, wd);
            }
        }
        let pin = self.files.get(path).ok_or("missing scratch writer handle")?;
        check(files::id(pin)? == files::id(file)?, "scratch writer handle changed")
    }

    pub(super) fn remove(&mut self, path: &Path) {
        if let Some(marks) = &mut self.marks {
            marks.remove(path);
        }
        self.files.remove(path);
        self.retained.remove(path);
    }

    pub(super) fn usage(&self) -> Usage {
        Usage {
            watched: self.marks.as_ref().map_or(0, |m| m.active.len()),
            open_file_pins: self.files.len(),
            bank_writes_without_proof_total: self.missed,
            retained_unpinned_saves: self.retained.len(),
        }
    }
}
