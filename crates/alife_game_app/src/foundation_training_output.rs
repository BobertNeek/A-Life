//! Failure diagnostics belong only to a directory this invocation created.

use std::{error::Error, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(crate) fn in_new_directory<T>(
    output: &Path,
    run: impl FnOnce() -> Result<T>,
    record_failure: impl FnOnce(&dyn Error),
) -> Result<T> {
    // create_dir is the ownership claim. An existence check before running the
    // operation would race another invocation and cannot establish ownership.
    std::fs::create_dir(output)?;
    let result = run();
    if let Err(error) = &result {
        record_failure(error.as_ref());
    }
    result
}
