//! Pin directory identities and check the actual writer's file identity.
//! No directory removal, recursive walk, or path from a deserialized manifest.
use std::{
    fs::{self, File, Metadata},
    path::{Component, Path},
};

use super::{check, Result};

pub(super) type Id = (u64, u64);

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
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::*;
        options
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
    }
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
    Ok((m.dev(), m.ino()))
}

#[cfg(not(any(unix, windows)))]
pub(super) fn id(_: &File) -> Result<Id> {
    Err("no stable file identity".into())
}

pub(super) fn open(path: &Path, deleting: bool) -> Result<File> {
    let meta = fs::symlink_metadata(path)?;
    check(meta.is_file() && direct(&meta), "indirect or special artifact")?;
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::*;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).share_mode(FILE_SHARE_READ);
        if deleting {
            options.access_mode(FILE_GENERIC_READ | DELETE);
        }
    }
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

#[cfg(unix)]
pub(super) fn unlink(file: &File, parent: &File, path: &Path) -> Result<()> {
    use std::{ffi::CString, os::unix::io::AsRawFd};
    unsafe extern "C" {
        fn unlinkat(fd: std::ffi::c_int, path: *const std::ffi::c_char, flags: std::ffi::c_int) -> std::ffi::c_int;
    }
    let name = CString::new(path.file_name().ok_or("missing leaf")?.as_encoded_bytes())?;
    check(id(&open(path, false)?)? == id(file)?, "artifact changed before unlink")?;
    // SAFETY: a single NUL-terminated leaf relative to our pinned directory.
    // unlinkat with zero flags cannot traverse a final symlink or remove a directory.
    if unsafe { unlinkat(parent.as_raw_fd(), name.as_ptr(), 0) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub(super) fn unlink(_: &File, _: &File, _: &Path) -> Result<()> {
    Err("unsupported platform".into())
}
