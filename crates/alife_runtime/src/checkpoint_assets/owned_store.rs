//! Per-world owned checkpoint asset stores (`<save_parent>/.<save_stem>.assets`).

use std::{
    collections::BTreeSet,
    fs, io,
    path::{Component, Path, PathBuf},
};

use alife_world::persistence::{AssetManifest, AssetPresence, PortableSaveFile};

use super::content_store::file_equals_bytes;
use crate::{bail_if, invalid, GameAppShellError};

type Res<T> = Result<T, GameAppShellError>;
const ASSET_OWNER_MARKER: &str = ".gpu-checkpoint-owner.lock";

/// Canonical per-world owned asset directory (`<save_parent>/.<save_stem>.assets`).
pub fn owned_world_asset_root(save_path: &Path) -> Result<PathBuf, GameAppShellError> {
    let parent = save_path.parent().ok_or_else(|| invalid("owned world save path requires a parent directory"))?;
    let name = save_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("owned world save path requires a UTF-8 file name"))?;
    bail_if!(
        name.ends_with([' ', '.']) || name.starts_with('.'),
        invalid("owned world save path must be a non-hidden .json file name")
    );
    let stem = name
        .strip_suffix(".json")
        .ok_or_else(|| invalid("owned world save path must use a lowercase .json extension"))?;
    bail_if!(
        stem.is_empty() || stem.contains('/') || stem.contains('\\') || stem.starts_with('.'),
        invalid("owned world save path requires a portable file stem")
    );
    Ok(parent.join(format!(".{stem}.assets")))
}

/// Returns `true` when `asset_root` is an initialized per-world owned asset directory.
pub fn is_owned_store_directory(asset_root: &Path) -> bool {
    asset_root.is_dir() && asset_root.join(ASSET_OWNER_MARKER).is_file()
}

/// Resolves the asset root for `save_path`, preferring its sibling `.<save_stem>.assets`
/// when initialized or containing a `gpu-brain` directory.
pub fn resolve_save_asset_root(save_path: &Path, fallback_asset_root: &Path) -> PathBuf {
    owned_world_asset_root(save_path)
        .ok()
        .filter(|p| is_owned_store_directory(p) || p.join("gpu-brain").is_dir())
        .unwrap_or_else(|| fallback_asset_root.to_path_buf())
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
    // New Game publishes to .<name>.phase3-staging before the final rename.
    let owner = save_path
        .file_name()
        .and_then(|name| name.to_str()?.strip_prefix('.')?.strip_suffix(".phase3-staging"))
        .map(|name| save_path.with_file_name(name));
    let expected = owned_world_asset_root(owner.as_deref().unwrap_or(save_path))?;
    let actual_canon = fs::canonicalize(asset_root)?;
    let err = || invalid("refusing to publish save into another world's owned asset store");
    bail_if!(actual_canon != fs::canonicalize(&expected).map_err(|_| err())?, err());
    Ok(())
}

#[test]
fn staging_can_publish_only_to_its_own_store() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let init = |name| initialize_owned_world_asset_root(&root.join(name), root, &AssetManifest::empty()).unwrap();
    let (a, b) = (init("a.json"), init("b.json"));
    let stage = root.join(".a.json.phase3-staging");
    verify_publish_target_matches_owned_store(&stage, &a).unwrap();
    assert!(verify_publish_target_matches_owned_store(&stage, &b).is_err());
    assert!(verify_publish_target_matches_owned_store(&root.join(".a.json"), &a).is_err());
}

fn init_owned_dir(target: &Path, created: bool, source: &Path, manifests: &[&AssetManifest]) -> Res<()> {
    let res = (|| {
        if created {
            fs::write(target.join(ASSET_OWNER_MARKER), [])?;
        }
        copy_manifest_inputs_into(source, target, manifests)
    })();
    if res.is_err() && created {
        let _ = fs::remove_dir_all(target);
    }
    res
}

/// Creates a new per-world owned asset root beside `save_path` and copies static manifest assets.
pub fn initialize_owned_world_asset_root(
    save_path: &Path,
    source_asset_root: &Path,
    static_assets: &AssetManifest,
) -> Result<PathBuf, GameAppShellError> {
    bail_if!(save_path.try_exists()?, invalid("refusing to initialize an owned asset store for an existing save"));
    let parent = save_path.parent().ok_or_else(|| invalid("owned world save path requires a parent directory"))?;
    fs::create_dir_all(parent)?;
    let owned = owned_world_asset_root(save_path)?;
    bail_if!(owned.try_exists()?, invalid("owned world asset store already exists"));
    fs::create_dir(&owned)?;
    init_owned_dir(&owned, true, source_asset_root, &[static_assets])?;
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
        bail_if!(
            !is_owned_store_directory(&target_root),
            invalid("target owned asset store path is not an initialized owned store directory")
        );
        false
    } else {
        bail_if!(
            target_save_path.try_exists()?,
            invalid("refusing to create an owned asset store beside an existing save without one")
        );
        fs::create_dir(&target_root)?;
        true
    };
    init_owned_dir(&target_root, created, source_asset_root, manifests)?;
    Ok(MaterializedOwnedCopy { asset_root: target_root, created, disarmed: false })
}

fn copy_manifest_inputs_into(source_root: &Path, target_root: &Path, manifests: &[&AssetManifest]) -> Res<()> {
    let mut seen = BTreeSet::new();
    for entry in manifests.iter().flat_map(|m| &m.entries) {
        if !seen.insert(entry.relative_path.as_str()) {
            continue;
        }
        let rel = validated_relative_path(&entry.relative_path)?;
        let src = source_root.join(&rel);
        if !src.is_file() {
            bail_if!(
                entry.presence != AssetPresence::Optional,
                invalid(format!("required manifest asset missing on disk: {}", entry.relative_path))
            );
            continue;
        }
        let (bytes, dst) = (fs::read(&src)?, target_root.join(&rel));
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        match alife_storage::write_new_atomic(&dst, &bytes) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                bail_if!(
                    !file_equals_bytes(&dst, &bytes)?,
                    invalid(format!("owned copy asset collision at {}", entry.relative_path))
                );
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn validated_relative_path(relative_path: &str) -> Res<PathBuf> {
    bail_if!(relative_path.is_empty(), invalid("asset manifest relative path is empty"));
    let mut out = PathBuf::new();
    for comp in Path::new(relative_path).components() {
        match comp {
            Component::Normal(part) => out.push(part),
            _ => return Err(invalid(format!("asset path contains non-normal component: {relative_path}"))),
        }
    }
    bail_if!(out.as_os_str().is_empty(), invalid("asset manifest relative path has no file component"));
    Ok(out)
}

/// Best-effort sweep of unreferenced `gpu-brain/` files inside an owned asset store.
pub(crate) fn reclaim_unreferenced_gpu_assets(asset_root: &Path, keep_saves: &[&PortableSaveFile]) {
    if !is_owned_store_directory(asset_root) {
        return;
    }
    let Ok(entries) = fs::read_dir(asset_root.join("gpu-brain")) else { return };
    let keep: BTreeSet<&str> = keep_saves
        .iter()
        .flat_map(|s| &s.assets.entries)
        .filter_map(|e| e.relative_path.strip_prefix("gpu-brain/"))
        .collect();
    for path in entries.flatten().map(|e| e.path()).filter(|p| p.is_file()) {
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| !n.starts_with('.') && !keep.contains(n)) {
            let _ = alife_storage::remove_file(&path);
        }
    }
}
