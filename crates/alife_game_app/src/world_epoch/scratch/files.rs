//! Pin directory identities and check the actual writer's file identity.
//! No directory removal, recursive walk, or path from a deserialized manifest.
use std::{
    fs::{self, File, Metadata},
    path::{Component, Path},
};

use super::{check, Result};

pub(super) type Id = (u64, u64);
pub(super) const PUBLISH_LOCK: &str = ".gpu-checkpoint-publish.lock";

// Bounded fallback when inotify is unavailable or out of watches. Respect
// the actual process limit, leaving headroom for the runner and a separate
// reserve for control files even during a burst of bank writes.
#[cfg(target_os = "linux")]
pub(super) fn pin_writer(file: &File, held: usize, bank: bool) -> Option<File> {
    const MAX_PINS: usize = 2048;
    let reserve = if bank { 64 } else { 0 };
    if held >= MAX_PINS - reserve {
        return None;
    }
    let limits = fs::read_to_string("/proc/self/limits").ok()?;
    let soft = limits
        .lines()
        .find_map(|s| s.strip_prefix("Max open files"))?
        .split_whitespace()
        .next()?
        .parse::<usize>()
        .ok()?;
    let open = fs::read_dir("/proc/self/fd").ok()?.try_fold(0usize, |n, fd| fd.ok().map(|_| n + 1))?;
    let headroom = (soft / 4).clamp(128, 1024);
    if soft.saturating_sub(open) <= headroom + reserve {
        return None;
    }
    file.try_clone().ok()
}

#[cfg(target_os = "linux")]
pub(super) const NO_FOLLOW: i32 =
    if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0x8000 } else { 0x20000 };

fn direct_options() -> fs::OpenOptions {
    let mut options = File::options();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(NO_FOLLOW | 0x800); // O_NONBLOCK also avoids waiting on a substituted FIFO.
    }
    options
}

// The publisher creates this permanent sibling. Neither create nor truncate it
// here. Keep the original handle so a replacement cannot inherit its identity.
pub(super) fn publisher(root: &Path) -> Result<File> {
    let path = root.join(PUBLISH_LOCK);
    let valid = |m: &Metadata| m.is_file() && direct(m) && m.len() == 0;
    check(valid(&fs::symlink_metadata(&path)?), "invalid publication lock")?;
    let mut options = direct_options();
    options.write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::*;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
    }
    let file = options.open(&path)?;
    check(valid(&file.metadata()?), "invalid publication lock handle")?;
    id(&file)?;
    Ok(file)
}

pub(super) fn try_publication(root: &Path, original: &File) -> Result<Option<File>> {
    let file = publisher(root)?;
    check(id(&file)? == id(original)?, "publication lock changed")?;
    match file.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => return Ok(None),
        Err(fs::TryLockError::Error(error)) => return Err(error.into()),
    }
    check(id(&publisher(root)?)? == id(original)?, "publication lock replaced")?;
    Ok(Some(file))
}

fn direct(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT == 0
    }
    #[cfg(not(windows))]
    {
        !meta.file_type().is_symlink()
    }
}

pub(super) fn directory(path: &Path) -> Result<File> {
    check(!path.components().any(|c| c == Component::ParentDir), "parent traversal")?;
    for parent in path.ancestors() {
        let meta = fs::symlink_metadata(parent)?;
        check(meta.is_dir() && direct(&meta), "indirect scratch directory")?;
    }
    let options = direct_options();
    #[cfg(windows)]
    let options = {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::*;
        let mut options = options;
        options
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
        options
    };
    let file = options.open(path)?;
    check(file.metadata()?.is_dir() && direct(&file.metadata()?), "invalid scratch directory")?;
    Ok(file)
}

#[cfg(windows)]
pub(super) fn id(file: &File) -> Result<Id> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::*;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the borrowed handle is live and info is a writable structure.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    check(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT == 0 && info.nNumberOfLinks == 1, "linked artifact")?;
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    check(index != 0, "no stable file identity")?;
    Ok((u64::from(info.dwVolumeSerialNumber), index))
}

#[cfg(unix)]
pub(super) fn id(file: &File) -> Result<Id> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata()?;
    check(m.is_dir() || m.nlink() == 1, "linked artifact")?;
    check(m.ino() != 0, "no stable file identity")?;
    Ok((m.dev(), m.ino()))
}

#[cfg(not(any(unix, windows)))]
pub(super) fn id(_: &File) -> Result<Id> {
    Err("no stable file identity".into())
}

pub(super) fn open(path: &Path, deleting: bool) -> Result<File> {
    let meta = fs::symlink_metadata(path)?;
    check(meta.is_file() && direct(&meta), "indirect or special artifact")?;
    let options = direct_options();
    #[cfg(windows)]
    let options = {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::*;
        let mut options = options;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).share_mode(FILE_SHARE_READ);
        if deleting {
            options.access_mode(FILE_GENERIC_READ | DELETE);
        }
        options
    };
    #[cfg(not(windows))]
    let _ = deleting;
    let file = options.open(path)?;
    check(file.metadata()?.is_file(), "not a regular artifact")?;
    id(&file)?;
    Ok(file)
}

#[cfg(windows)]
pub(super) fn unlink(file: &File, _: &File, _: &Path) -> Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::*;
    let info = FILE_DISPOSITION_INFO { DeleteFile: true };
    // SAFETY: mark only the verified, exclusively held handle for deletion.
    // The call is synchronous and the structure lives through the call.
    let success = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfo,
            std::ptr::from_ref(&info).cast(),
            std::mem::size_of_val(&info) as u32,
        )
    };
    if success == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(super) fn unlink(_: &File, _: &File, _: &Path) -> Result<()> {
    Err("unsupported platform".into())
}
