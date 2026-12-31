//! Per-world owned checkpoint asset stores (`<save_parent>/.<save_stem>.assets`).

use std::{
    collections::BTreeSet,
    fs, io,
    path::{Component, Path, PathBuf},
};

use alife_world::persistence::{AssetManifest, AssetPresence, PortableSaveFile};

use super::content_store::file_equals_bytes;
use crate::GameAppShellError;

const ASSET_OWNER_MARKER: &str = ".gpu-checkpoint-owner.lock";

fn invalid(msg: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.into() }
}

/// Canonical per-world owned asset directory (`<save_parent>/.<save_stem>.assets`).
pub fn owned_world_asset_root(save_path: &Path) -> Result<PathBuf, GameAppShellError> {
    let parent = save_path.parent().ok_or_else(|| invalid("owned world save path requires a parent directory"))?;
    let name = save_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("owned world save path requires a UTF-8 file name"))?;
    if name.ends_with([' ', '.']) || name.starts_with('.') {
        return Err(invalid("owned world save path must be a non-hidden .json file name"));
    }
    let Some(stem) = name.strip_suffix(".json") else {
        return Err(invalid("owned world save path must use a lowercase .json extension"));
    };
    if stem.is_empty() || stem.contains('/') || stem.contains('\\') || stem.starts_with('.') {
        return Err(invalid("owned world save path requires a portable file stem"));
    }
    Ok(parent.join(format!(".{stem}.assets")))
}

/// Returns `true` when `asset_root` is an initialized per-world owned asset directory.
pub fn is_owned_store_directory(asset_root: &Path) -> bool {
    asset_root.is_dir() && asset_root.join(ASSET_OWNER_MARKER).is_file()
}

/// Resolves the asset root for `save_path`, preferring its sibling `.<save_stem>.assets`
/// when initialized or containing a `gpu-brain` directory.
pub fn resolve_save_asset_root(save_path: &Path, fallback_asset_root: &Path) -> PathBuf {
    if let Ok(owned) = owned_world_asset_root(save_path) {
        if is_owned_store_directory(&owned) || owned.join("gpu-brain").is_dir() {
            return owned;
        }
    }
    fallback_asset_root.to_path_buf()
}

/// Verifies that publishing `save_path` against `asset_root` does not target another
/// world's owned `.assets` store. Shared asset roots always pass.
pub(crate) fn verify_publish_target_matches_owned_store(
    save_path: &Path,
    asset_root: &Path,
) -> Result<(), GameAppShellError> {
    if !is_owned_store_directory(asset_root) {
        return Ok(());
    }
    let expected = owned_world_asset_root(save_path)?;
    let actual_canon = fs::canonicalize(asset_root)?;
    let expected_canon = fs::canonicalize(&expected)
        .map_err(|_| invalid("refusing to publish save into another world's owned asset store"))?;
    if actual_canon != expected_canon {
        return Err(invalid("refusing to publish save into another world's owned asset store"));
    }
    Ok(())
}

/// Creates a new per-world owned asset root beside `save_path` and copies static manifest assets.
pub fn initialize_owned_world_asset_root(
    save_path: &Path,
    source_asset_root: &Path,
    static_assets: &AssetManifest,
) -> Result<PathBuf, GameAppShellError> {
    if save_path.try_exists()? {
        return Err(invalid("refusing to initialize an owned asset store for an existing save"));
    }
    let parent = save_path.parent().ok_or_else(|| invalid("owned world save path requires a parent directory"))?;
    fs::create_dir_all(parent)?;
    let owned = owned_world_asset_root(save_path)?;
    if owned.try_exists()? {
        return Err(invalid("owned world asset store already exists"));
    }
    fs::create_dir(&owned)?;
    let init_res = (|| -> Result<(), GameAppShellError> {
        fs::write(owned.join(ASSET_OWNER_MARKER), [])?;
        copy_manifest_inputs_into(source_asset_root, &owned, &[static_assets])?;
        Ok(())
    })();
    if let Err(error) = init_res {
        let _ = fs::remove_dir_all(&owned);
        return Err(error);
    }
    Ok(owned)
}

/// RAII guard for an owned asset copy created or updated before publishing a snapshot.
#[derive(Debug)]
pub struct MaterializedOwnedCopy {
    asset_root: PathBuf,
    created: bool,
    disarmed: bool,
}

impl MaterializedOwnedCopy {
    pub fn asset_root(&self) -> &Path {
        &self.asset_root
    }

    pub fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for MaterializedOwnedCopy {
    fn drop(&mut self) {
        if self.created && !self.disarmed {
            let _ = fs::remove_dir_all(&self.asset_root);
        }
    }
}

/// Materializes an owned asset store beside `target_save_path` for an independent save copy.
pub fn materialize_owned_copy_assets(
    target_save_path: &Path,
    source_asset_root: &Path,
    manifests: &[&AssetManifest],
) -> Result<MaterializedOwnedCopy, GameAppShellError> {
    let parent = target_save_path.parent().ok_or_else(|| invalid("copy save path requires a parent directory"))?;
    fs::create_dir_all(parent)?;
    let target_root = owned_world_asset_root(target_save_path)?;
    let created = if target_root.try_exists()? {
        if !is_owned_store_directory(&target_root) {
            return Err(invalid("target owned asset store path is not an initialized owned store directory"));
        }
        false
    } else {
        if target_save_path.try_exists()? {
            return Err(invalid("refusing to create an owned asset store beside an existing save without one"));
        }
        fs::create_dir(&target_root)?;
        true
    };

    let init_res = (|| -> Result<(), GameAppShellError> {
        if created {
            fs::write(target_root.join(ASSET_OWNER_MARKER), [])?;
        }
        copy_manifest_inputs_into(source_asset_root, &target_root, manifests)
    })();
    match init_res {
        Ok(()) => Ok(MaterializedOwnedCopy { asset_root: target_root, created, disarmed: false }),
        Err(error) => {
            if created {
                let _ = fs::remove_dir_all(&target_root);
            }
            Err(error)
        }
    }
}

fn copy_manifest_inputs_into(
    source_root: &Path,
    target_root: &Path,
    manifests: &[&AssetManifest],
) -> Result<(), GameAppShellError> {
    let mut seen = BTreeSet::new();
    for manifest in manifests {
        for entry in &manifest.entries {
            if !seen.insert(entry.relative_path.as_str()) {
                continue;
            }
            let rel = validated_relative_path(&entry.relative_path)?;
            let src = source_root.join(&rel);
            if !src.is_file() {
                if entry.presence == AssetPresence::Optional {
                    continue;
                }
                return Err(invalid(format!("required manifest asset missing on disk: {}", entry.relative_path)));
            }
            let bytes = fs::read(&src)?;
            let dst = target_root.join(&rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            match alife_storage::write_new_atomic(&dst, &bytes) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    if !file_equals_bytes(&dst, &bytes)? {
                        return Err(invalid(format!("owned copy asset collision at {}", entry.relative_path)));
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

fn validated_relative_path(relative_path: &str) -> Result<PathBuf, GameAppShellError> {
    if relative_path.is_empty() {
        return Err(invalid("asset manifest relative path is empty"));
    }
    let mut out = PathBuf::new();
    for comp in Path::new(relative_path).components() {
        match comp {
            Component::Normal(part) => out.push(part),
            _ => return Err(invalid(format!("asset path contains non-normal component: {relative_path}"))),
        }
    }
    if out.as_os_str().is_empty() {
        return Err(invalid("asset manifest relative path has no file component"));
    }
    Ok(out)
}

/// Best-effort sweep of unreferenced `gpu-brain/` files inside an owned asset store.
pub(crate) fn reclaim_unreferenced_gpu_assets(asset_root: &Path, keep_saves: &[&PortableSaveFile]) {
    if !is_owned_store_directory(asset_root) {
        return;
    }
    let gpu_dir = asset_root.join("gpu-brain");
    let Ok(entries) = fs::read_dir(&gpu_dir) else {
        return;
    };
    let mut keep = BTreeSet::new();
    for save in keep_saves {
        for entry in &save.assets.entries {
            if let Some(name) = entry.relative_path.strip_prefix("gpu-brain/") {
                keep.insert(name.to_string());
            }
        }
    }
    for item in entries.flatten() {
        let path = item.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with('.') && !keep.contains(name) {
            let _ = alife_storage::remove_file(&path);
        }
    }
}
