//! Linux has no unlink-by-handle. Move the leaf under a new private directory
//! before checking its identity again. Never unlink at the original name.
use std::{
    collections::hash_map::RandomState,
    ffi::{c_char, c_int, c_uint, CStr, CString},
    fs::File,
    hash::BuildHasher,
    io,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::MetadataExt,
    },
    path::{Path, PathBuf},
};

use super::{check, files, Result, Stamp};

const O_PATH: c_int = 0o10000000;
const O_CLOEXEC: c_int = 0x80000;
const RENAME_NOREPLACE: c_uint = 1;

unsafe extern "C" {
    fn mkdirat(fd: c_int, name: *const c_char, mode: c_uint) -> c_int;
    fn openat(fd: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
    fn renameat2(from: c_int, src: *const c_char, to: c_int, dst: *const c_char, flags: c_uint) -> c_int;
    fn unlinkat(fd: c_int, name: *const c_char, flags: c_int) -> c_int;
    fn geteuid() -> c_uint;
}

fn pin(parent: &File, name: &CStr) -> io::Result<File> {
    // SAFETY: live dirfd and a single NUL-terminated leaf. O_PATH neither
    // opens a substituted device for I/O nor follows a final symlink here.
    let fd = unsafe { openat(parent.as_raw_fd(), name.as_ptr(), O_PATH | O_CLOEXEC | files::NO_FOLLOW) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: openat returned a new descriptor owned only by this File.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn move_leaf(from: &File, to: &File, leaf: &CStr) -> io::Result<()> {
    // SAFETY: both directories are pinned and the same single leaf lives
    // through the call. There is no fallback to an overwriting rename.
    let rc = unsafe { renameat2(from.as_raw_fd(), leaf.as_ptr(), to.as_raw_fd(), leaf.as_ptr(), RENAME_NOREPLACE) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// One directory per private run. No drop cleanup: after an interruption
// or a competing write it can contain the only copy of a displaced file.
pub(super) struct Quarantine {
    parent: File,
    dir: File,
    name: CString,
    path: PathBuf,
}

impl Quarantine {
    pub(super) fn create(parent: &File, root: &Path) -> Result<Self> {
        let nonce = RandomState::new().hash_one(std::process::id());
        let leaf = format!(".epoch-quarantine-{nonce:016x}");
        let name = CString::new(leaf.as_str())?;
        // SAFETY: create a fresh child of our pinned GPU directory. Even an
        // existing empty directory is refused, never adopted.
        if unsafe { mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        let dir = pin(parent, &name)?;
        let quarantine = Self { parent: parent.try_clone()?, dir, name, path: root.join(leaf) };
        quarantine.validate()?;
        Ok(quarantine)
    }

    fn validate(&self) -> Result<()> {
        let meta = self.dir.metadata()?;
        // SAFETY: geteuid takes no arguments and cannot fail.
        let owner = unsafe { geteuid() };
        check(
            meta.is_dir()
                && meta.mode() & 0o7777 == 0o700
                && meta.uid() == owner
                && files::id(&self.dir)? == files::id(&pin(&self.parent, &self.name)?)?,
            "scratch quarantine changed",
        )
    }

    pub(super) fn retire(&self, verified: &mut File, stamp: &Stamp, parent: &File, path: &Path) -> Result<()> {
        self.isolate(parent, path, |isolated| {
            check(files::id(isolated)? == stamp.id, "artifact replaced during isolation")?;
            // A writer with an existing handle could have changed this same
            // inode between the first digest and the move into quarantine.
            stamp.verify(verified)
        })
    }

    fn isolate(&self, parent: &File, path: &Path, verify: impl FnOnce(&File) -> Result<()>) -> Result<()> {
        self.validate()?;
        let leaf = path.file_name().ok_or("missing scratch leaf")?;
        let name = CString::new(leaf.as_encoded_bytes())?;
        move_leaf(parent, &self.dir, &name)?;
        let retire = (|| -> Result<()> {
            self.validate()?;
            let isolated = pin(&self.dir, &name)?;
            check(isolated.metadata()?.is_file(), "non-file isolated")?;
            verify(&isolated)?;
            // SAFETY: only the verified leaf inside this process's private
            // directory is unlinked. No path lookup in the writer's namespace.
            if unsafe { unlinkat(self.dir.as_raw_fd(), name.as_ptr(), 0) } != 0 {
                return Err(io::Error::last_os_error().into());
            }
            Ok(())
        })();
        if let Err(error) = retire {
            return match move_leaf(&self.dir, parent, &name) {
                Ok(()) => Err(format!("{error}; restored {}", path.display()).into()),
                Err(restore) => {
                    Err(format!("{error}; restore failed ({restore}); preserved at {}", self.path.join(leaf).display())
                        .into())
                }
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_storage::TemporaryDirectory;
    use std::{fs, os::unix::fs::PermissionsExt};

    #[test]
    fn replacement_at_isolation_is_restored() -> Result<()> {
        let temp = TemporaryDirectory::new()?;
        let root = temp.path();
        let parent = files::directory(root)?;
        let private = Quarantine::create(&parent, root)?;
        let path = root.join("asset");
        let moved = root.join("moved");
        fs::write(&path, b"original")?;
        let mut original = files::open(&path, true)?;
        let stamp = Stamp::written(&original, b"original")?;
        stamp.verify(&mut original)?;
        fs::rename(&path, &moved)?;
        fs::write(&path, b"replacement")?;
        let error = private.retire(&mut original, &stamp, &parent, &path).unwrap_err();
        assert!(error.to_string().contains("restored"));
        assert_eq!(fs::read(&path)?, b"replacement");
        assert_eq!(fs::read(moved)?, b"original");
        assert!(fs::read_dir(&private.path)?.next().is_none());
        Ok(())
    }

    #[test]
    fn changed_bytes_on_the_same_inode_are_restored() -> Result<()> {
        use std::io::Write;
        let temp = TemporaryDirectory::new()?;
        let root = temp.path();
        let parent = files::directory(root)?;
        let private = Quarantine::create(&parent, root)?;
        let path = root.join("asset");
        fs::write(&path, b"original")?;
        let mut writer = File::options().write(true).open(&path)?;
        let mut original = files::open(&path, true)?;
        let stamp = Stamp::written(&original, b"original")?;
        stamp.verify(&mut original)?;
        writer.write_all(b"changed!")?;
        assert_eq!(files::id(&writer)?, stamp.id);
        let error = private.retire(&mut original, &stamp, &parent, &path).unwrap_err();
        assert!(error.to_string().contains("scratch contents changed"));
        assert_eq!(fs::read(path)?, b"changed!");
        assert!(fs::read_dir(&private.path)?.next().is_none());
        Ok(())
    }

    #[test]
    fn restore_never_overwrites_a_concurrent_file() -> Result<()> {
        let temp = TemporaryDirectory::new()?;
        let root = temp.path();
        let parent = files::directory(root)?;
        let private = Quarantine::create(&parent, root)?;
        let path = root.join("asset");
        let preserved = private.path.join("asset");
        fs::write(&path, b"replacement")?;
        let error = private
            .isolate(&parent, &path, |_| {
                File::create_new(&path)?;
                fs::write(&path, b"concurrent")?;
                Err("wrong identity".into())
            })
            .unwrap_err();
        assert!(error.to_string().contains(&preserved.display().to_string()));
        drop(private);
        assert_eq!(fs::read(path)?, b"concurrent");
        assert_eq!(fs::read(preserved)?, b"replacement");
        Ok(())
    }

    #[test]
    fn occupied_or_nonprivate_quarantine_cannot_retire_a_file() -> Result<()> {
        let temp = TemporaryDirectory::new()?;
        let root = temp.path();
        let parent = files::directory(root)?;
        let private = Quarantine::create(&parent, root)?;
        let path = root.join("asset");
        let occupied = private.path.join("asset");
        fs::write(&occupied, b"occupied")?;
        fs::write(&path, b"original")?;
        let mut original = files::open(&path, true)?;
        let stamp = Stamp::written(&original, b"original")?;
        assert!(private.retire(&mut original, &stamp, &parent, &path).is_err());
        assert_eq!(fs::read(&occupied)?, b"occupied");
        fs::set_permissions(&private.path, fs::Permissions::from_mode(0o755))?;
        assert!(private
            .retire(&mut original, &stamp, &parent, &path)
            .unwrap_err()
            .to_string()
            .contains("quarantine changed"));
        assert_eq!(fs::read(path)?, b"original");
        Ok(())
    }
}
