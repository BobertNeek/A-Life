use super::{PersistenceError, PortableSaveFile};
use std::{
    fs::{File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static SAVE_SEQUENCE: AtomicU64 = AtomicU64::new(1);

pub(super) fn write(destination: &Path, save: &PortableSaveFile) -> Result<(), PersistenceError> {
    let parent = destination.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let (staged, file) = create_staged_file(parent)?;
    let result = (|| -> Result<(), PersistenceError> {
        let mut output = BufWriter::with_capacity(64 * 1024, alife_storage::writer(&staged, file)?);
        serde_json::to_writer_pretty(&mut output, save).map_err(|error| {
            if error.is_io() {
                PersistenceError::Io(error.into())
            } else {
                PersistenceError::Json(error)
            }
        })?;
        output.flush()?;
        output.get_ref().sync_all()?;
        Ok(())
    })();
    // The staged writer must close before replacement or cleanup on Windows.
    if let Err(error) = result.and_then(|()| alife_storage::rename(&staged, destination).map_err(PersistenceError::Io))
    {
        let _ = alife_storage::remove_file(&staged);
        return Err(error);
    }
    // A failure here is reported even though the complete new save is already
    // visible. Never remove the published save after a directory-sync error.
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}

fn create_staged_file(parent: &Path) -> io::Result<(PathBuf, File)> {
    loop {
        let staged = parent.join(format!(
            ".alife-portable-save-{}-{}.tmp",
            std::process::id(),
            SAVE_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new().write(true).create_new(true).open(&staged) {
            Ok(file) => return Ok((staged, file)),
            // A previous process may have left recoverable staging data with
            // a reused PID. Keep it intact and allocate a different sibling.
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
}
