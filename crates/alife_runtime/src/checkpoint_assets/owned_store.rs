//! Opt-in per-world owned checkpoint asset stores (`<save_parent>/.<save_stem>.assets`).
//!
//! Legacy and shared asset roots never create lock files or a provenance ledger,
//! and never trigger reclamation. Automatic retirement is strictly limited to
//! new, demonstrably private Windows worlds on local fixed NTFS volumes with
//! positive BLAKE3-256 provenance, OS `FileId`-keyed retention, and active
//! cooperative reader/writer leases.

#[cfg(windows)]
use std::io::{Seek, SeekFrom};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex},
};

use alife_core::Blake3Digest;
use alife_world::persistence::{AssetManifest, AssetPresence, PortableSaveFile};
use serde::{Deserialize, Serialize};

use super::content_store::{file_handle_equals_bytes, is_exact_gpu_checkpoint_writer_entry};
#[cfg(windows)]
use super::durable_manifest::{
    parse_authority_pointer, reserved_publication_name, GpuCheckpointAuthorityPointerV1, GpuLoadedSaveManifest,
    PUBLISH_LOCK,
};
use crate::GameAppShellError;

pub(crate) const ASSET_OWNER_LOCK: &str = ".gpu-checkpoint-owner.lock";
pub(crate) const ASSET_LEASE_LOCK: &str = ".gpu-checkpoint-lease.lock";
pub(crate) const ASSET_LEDGER_FILE: &str = ".gpu-checkpoint-ledger.v1.json";

const OWNED_STORE_LEDGER_SCHEMA: &str = "alife.gpu-checkpoint-owned-ledger";
const OWNED_STORE_LEDGER_SCHEMA_VERSION: u16 = 1;
#[cfg(windows)]
const MAX_RETIRED_GENERATIONS_PER_COMMIT: usize = 2;
#[cfg(windows)]
const FVR05_PRODUCTION_UX_SCHEMA: &str = "alife.fvr05.production_ux.v1";

fn invalid(msg: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.into() }
}

/// Canonical per-world owned asset directory (`<save_parent>/.<save_stem>.assets`).
/// Requires a lowercase `.json` file name so distinct extensions (e.g., `.bak`)
/// cannot collide on the same owned store.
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

/// Returns `true` only when `asset_root` is a plain non-reparse directory with
/// initialized zero-byte owner and lease lock files.
pub fn is_owned_store_directory(asset_root: &Path) -> bool {
    is_plain_directory(asset_root) && has_initialized_owned_locks(asset_root)
}

/// Resolves the asset root for `save_path`, preferring its sibling
/// `.<save_stem>.assets` only when it is a plain non-reparse directory with
/// initialized owned-store locks or a plain `gpu-brain` subdirectory. Legacy
/// worlds and stray empty directories fall back to `fallback_asset_root`.
pub fn resolve_save_asset_root(save_path: &Path, fallback_asset_root: &Path) -> PathBuf {
    if let Ok(owned) = owned_world_asset_root(save_path) {
        if is_plain_directory(&owned)
            && (has_initialized_owned_locks(&owned) || is_plain_directory(&owned.join("gpu-brain")))
        {
            return owned;
        }
    }
    fallback_asset_root.to_path_buf()
}

fn has_initialized_owned_locks(asset_root: &Path) -> bool {
    is_plain_zero_byte_file(&asset_root.join(ASSET_OWNER_LOCK))
        && is_plain_zero_byte_file(&asset_root.join(ASSET_LEASE_LOCK))
}

fn has_any_owned_store_marker(asset_root: &Path) -> Result<bool, GameAppShellError> {
    for marker in [ASSET_OWNER_LOCK, ASSET_LEASE_LOCK, ASSET_LEDGER_FILE] {
        match fs::symlink_metadata(asset_root.join(marker)) {
            Ok(_) => return Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(false)
}

/// Verifies that publishing `save_path` against `asset_root` cannot alias
/// another world's or another directory's owned `.assets` store. Legacy shared
/// stores (with no owned-store markers) always pass.
pub(crate) fn verify_publish_target_matches_owned_store(
    save_path: &Path,
    asset_root: &Path,
) -> Result<(), GameAppShellError> {
    if !has_any_owned_store_marker(asset_root)? {
        return Ok(());
    }
    let (owner_save_name, _) = canonical_owner_save_name(save_path)
        .ok_or_else(|| invalid("refusing to publish non-canonical save path into an owned asset store"))?;
    let parent = save_path.parent().ok_or_else(|| invalid("owned world save path requires a parent directory"))?;
    let expected = owned_world_asset_root(&parent.join(owner_save_name))?;
    let actual_id = dir_file_id(asset_root)?;
    let expected_id = dir_file_id(&expected)
        .map_err(|_| invalid("refusing to publish save into another world's owned asset store"))?;
    if actual_id != expected_id {
        return Err(invalid("refusing to publish save into another world's owned asset store"));
    }
    Ok(())
}

/// Creates a brand-new per-world owned asset root beside `save_path`, writing
/// its zero-byte owner/lease locks, empty BLAKE3 provenance ledger, and atomic
/// copies of the static manifest inputs. Fails if either `save_path` or its
/// owned asset root already exists, and removes the directory on any error.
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
        create_zero_byte_lock_file(&owned.join(ASSET_OWNER_LOCK))?;
        create_zero_byte_lock_file(&owned.join(ASSET_LEASE_LOCK))?;
        write_initial_ledger(&owned)?;
        copy_manifest_inputs_into(source_asset_root, &owned, &[static_assets])?;
        Ok(())
    })();
    if let Err(error) = init_res {
        let _ = fs::remove_dir_all(owned);
        return Err(error);
    }
    Ok(owned)
}

/// RAII guard for a self-contained owned asset copy created or updated before
/// publishing a snapshot. Holds an `AssetLease` across publication and removes
/// a newly created directory on drop unless `disarm()` is called after commit.
#[derive(Debug)]
pub struct MaterializedOwnedCopy {
    asset_root: PathBuf,
    created: bool,
    lease: Option<AssetLease>,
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
        // Release the shared lease handle before deleting on Windows.
        self.lease = None;
        if self.created && !self.disarmed {
            let _ = fs::remove_dir_all(&self.asset_root);
        }
    }
}

/// Materializes a self-contained owned asset store beside `target_save_path`
/// for independent copies (manual Save-As / `LoadExisting` runtime copies) when
/// the source world resides in an owned store. Writes atomically, walks every
/// directory component without following reparse points, holds an `AssetLease`
/// on existing targets, and refuses to create a new `.assets` directory beside
/// a save that uses a shared asset directory.
pub fn materialize_owned_copy_assets(
    target_save_path: &Path,
    source_asset_root: &Path,
    manifests: &[&AssetManifest],
) -> Result<MaterializedOwnedCopy, GameAppShellError> {
    let parent = target_save_path.parent().ok_or_else(|| invalid("copy save path requires a parent directory"))?;
    fs::create_dir_all(parent)?;
    let target_root = owned_world_asset_root(target_save_path)?;
    let created = match fs::symlink_metadata(&target_root) {
        Ok(md) => {
            if is_reparse_point(&md) || !md.is_dir() || !has_initialized_owned_locks(&target_root) {
                return Err(invalid("target owned asset store path is not an initialized owned store directory"));
            }
            false
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if target_save_path.try_exists()? {
                return Err(invalid(
                    "refusing to create an owned asset store beside an existing legacy save without one",
                ));
            }
            fs::create_dir(&target_root)?;
            true
        }
        Err(e) => return Err(e.into()),
    };

    let init_res = (|| -> Result<AssetLease, GameAppShellError> {
        if created {
            create_zero_byte_lock_file(&target_root.join(ASSET_OWNER_LOCK))?;
            create_zero_byte_lock_file(&target_root.join(ASSET_LEASE_LOCK))?;
            write_initial_ledger(&target_root)?;
        }
        let canonical_target = fs::canonicalize(&target_root)?;
        let _source_lease = AssetLease::acquire_shared(source_asset_root)?;
        let lease = AssetLease::acquire_shared(&canonical_target)?;
        copy_manifest_inputs_into(source_asset_root, &canonical_target, manifests)?;
        Ok(lease)
    })();
    match init_res {
        Ok(lease) => {
            Ok(MaterializedOwnedCopy { asset_root: target_root, created, lease: Some(lease), disarmed: false })
        }
        Err(error) => {
            if created {
                let _ = fs::remove_dir_all(target_root);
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
    let canonical_source = fs::canonicalize(source_root)?;
    let canonical_target = fs::canonicalize(target_root)?;
    let mut seen = BTreeSet::new();
    for manifest in manifests {
        for entry in &manifest.entries {
            if !seen.insert(entry.relative_path.as_str()) {
                continue;
            }
            let components = validated_normal_components(&entry.relative_path)?;
            let source = walk_existing_file_direct(&canonical_source, &components)?;
            let Some(source) = source else {
                if entry.presence == AssetPresence::Optional {
                    continue;
                }
                return Err(invalid(format!("required manifest asset missing on disk: {}", entry.relative_path)));
            };
            let mut src_file = open_regular_direct(&source, false)?;
            let mut src_bytes = Vec::new();
            io::Read::read_to_end(&mut src_file, &mut src_bytes)?;
            drop(src_file);

            let target = ensure_direct_target_file_path(&canonical_target, &components)?;
            match alife_storage::write_new_atomic(&target, &src_bytes) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    let mut existing = open_regular_direct(&target, false)?;
                    if !file_handle_equals_bytes(&mut existing, &src_bytes)? {
                        return Err(invalid(format!("owned copy asset collision at {}", entry.relative_path)));
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

fn validated_normal_components(relative_path: &str) -> Result<Vec<&std::ffi::OsStr>, GameAppShellError> {
    if relative_path.is_empty() {
        return Err(invalid("asset manifest relative path is empty"));
    }
    let mut out = Vec::new();
    for comp in Path::new(relative_path).components() {
        match comp {
            Component::Normal(part) => out.push(part),
            _ => return Err(invalid(format!("asset path contains non-normal component: {relative_path}"))),
        }
    }
    if out.is_empty() {
        return Err(invalid("asset manifest relative path has no file component"));
    }
    Ok(out)
}

fn walk_existing_file_direct(
    root: &Path,
    components: &[&std::ffi::OsStr],
) -> Result<Option<PathBuf>, GameAppShellError> {
    let mut cur = root.to_path_buf();
    for (idx, part) in components.iter().enumerate() {
        cur.push(part);
        let is_last = idx + 1 == components.len();
        match fs::symlink_metadata(&cur) {
            Ok(md) => {
                if is_reparse_point(&md) {
                    return Err(invalid(format!("asset path traverses a reparse point: {}", cur.display())));
                }
                if is_last {
                    if !md.is_file() {
                        return Err(invalid(format!("asset path is not a regular file: {}", cur.display())));
                    }
                    return Ok(Some(cur));
                }
                if !md.is_dir() {
                    return Err(invalid(format!("asset directory component is not a directory: {}", cur.display())));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(None)
}

fn ensure_direct_target_file_path(
    target_root: &Path,
    components: &[&std::ffi::OsStr],
) -> Result<PathBuf, GameAppShellError> {
    let mut cur = target_root.to_path_buf();
    for (idx, part) in components.iter().enumerate() {
        cur.push(part);
        let is_last = idx + 1 == components.len();
        if is_last {
            match fs::symlink_metadata(&cur) {
                Ok(md) if is_reparse_point(&md) || !md.is_file() => {
                    return Err(invalid(format!("target asset path is not a regular file: {}", cur.display())));
                }
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        } else {
            match fs::symlink_metadata(&cur) {
                Ok(md) if !is_reparse_point(&md) && md.is_dir() => {}
                Ok(_) => {
                    return Err(invalid(format!(
                        "target asset directory traverses a reparse point or non-directory: {}",
                        cur.display()
                    )));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => match fs::create_dir(&cur) {
                    Ok(()) => {}
                    Err(ce) if ce.kind() == io::ErrorKind::AlreadyExists => {
                        if !is_plain_directory(&cur) {
                            return Err(invalid(format!(
                                "target asset directory changed to non-plain directory: {}",
                                cur.display()
                            )));
                        }
                    }
                    Err(ce) => return Err(ce.into()),
                },
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(cur)
}

// ============================================================================
// Provenance Ledger (`.gpu-checkpoint-ledger.v1.json`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct OwnedStoreLedgerV1 {
    schema: String,
    schema_version: u16,
    #[serde(default)]
    tainted: bool,
    world_identity: Option<OwnedLedgerWorldIdentityV1>,
    generations: Vec<OwnedLedgerGenerationV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct OwnedLedgerWorldIdentityV1 {
    save_id: String,
    deterministic_seed: u64,
    owner_save_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct OwnedLedgerGenerationV1 {
    generation: u64,
    save_file_name: String,
    save_blake3: String,
    save_size_bytes: u64,
    pinned: bool,
    referenced_assets: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    optional_referenced_assets: Vec<String>,
    writer_assets: Vec<OwnedLedgerAssetV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct OwnedLedgerAssetV1 {
    relative_path: String,
    blake3: String,
    size_bytes: u64,
}

impl OwnedStoreLedgerV1 {
    fn empty() -> Self {
        Self {
            schema: OWNED_STORE_LEDGER_SCHEMA.to_string(),
            schema_version: OWNED_STORE_LEDGER_SCHEMA_VERSION,
            tainted: false,
            world_identity: None,
            generations: Vec::new(),
        }
    }

    fn validate_structure(&self) -> bool {
        if self.schema != OWNED_STORE_LEDGER_SCHEMA || self.schema_version != OWNED_STORE_LEDGER_SCHEMA_VERSION {
            return false;
        }
        if let Some(id) = &self.world_identity {
            if id.save_id.is_empty() || id.owner_save_name.is_empty() {
                return false;
            }
        }
        self.generations.iter().all(|g| {
            g.generation > 0
                && !g.save_file_name.is_empty()
                && g.save_size_bytes > 0
                && g.save_blake3.parse::<Blake3Digest>().is_ok()
                && (!g.pinned || g.save_file_name.starts_with('.'))
                && g.referenced_assets.iter().all(|r| !r.is_empty())
                && g.optional_referenced_assets.iter().all(|r| !r.is_empty())
                && g.writer_assets.iter().all(|a| {
                    is_gpu_brain_relative_path(&a.relative_path)
                        && a.size_bytes > 0
                        && a.blake3.parse::<Blake3Digest>().is_ok()
                })
        })
    }

    #[cfg(windows)]
    fn matches_world(&self, save_id: &str, deterministic_seed: u64, owner_save_name: &str) -> bool {
        let Some(id) = &self.world_identity else {
            return false;
        };
        id.save_id == save_id
            && id.deterministic_seed == deterministic_seed
            && same_file_name(&id.owner_save_name, owner_save_name)
    }
}

fn write_initial_ledger(asset_root: &Path) -> Result<(), GameAppShellError> {
    let bytes = serde_json::to_vec_pretty(&OwnedStoreLedgerV1::empty())?;
    alife_storage::write_new_atomic(asset_root.join(ASSET_LEDGER_FILE), bytes)?;
    Ok(())
}

fn read_ledger_direct(asset_root: &Path) -> io::Result<Option<OwnedStoreLedgerV1>> {
    let path = asset_root.join(ASSET_LEDGER_FILE);
    let mut file = match open_regular_direct(&path, false) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    #[cfg(windows)]
    {
        if file_link_count(&file)? != 1 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "owned store ledger is hardlinked"));
        }
    }
    let mut bytes = Vec::new();
    io::Read::read_to_end(&mut file, &mut bytes)?;
    let ledger: OwnedStoreLedgerV1 = serde_json::from_slice(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid owned store ledger: {e}")))?;
    if !ledger.validate_structure() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "owned store ledger failed schema validation"));
    }
    Ok(Some(ledger))
}

fn canonical_owner_save_name(save_path: &Path) -> Option<(String, bool)> {
    let name = save_path.file_name()?.to_str()?;
    if let Some(inner) = name.strip_prefix('.').and_then(|s| s.strip_suffix(".phase3-staging")) {
        if !inner.is_empty() && inner.ends_with(".json") {
            return Some((inner.to_string(), true));
        }
        return None;
    }
    if name.ends_with(".json") && !name.starts_with('.') {
        return Some((name.to_string(), false));
    }
    None
}

/// Records cryptographic BLAKE3-256 provenance for a durably committed exact
/// generation in `<asset_root>/.gpu-checkpoint-ledger.v1.json` when `asset_root`
/// has an owned-store ledger. Best-effort: never fails an already-committed save,
/// and marks the ledger `tainted` if a different world identity commits to it.
pub(crate) fn record_committed_generation(
    save_path: &Path,
    asset_root: &Path,
    generation: u64,
    save_file_name: &str,
    save_bytes: &[u8],
    save: &PortableSaveFile,
) {
    let _ = record_committed_generation_inner(save_path, asset_root, generation, save_file_name, save_bytes, save);
}

fn record_committed_generation_inner(
    save_path: &Path,
    asset_root: &Path,
    generation: u64,
    save_file_name: &str,
    save_bytes: &[u8],
    save: &PortableSaveFile,
) -> Result<(), &'static str> {
    let Some(mut ledger) = read_ledger_direct(asset_root).map_err(|_| "unreadable ledger")? else {
        return Ok(());
    };
    if ledger.tainted {
        return Ok(());
    }
    let Some((owner_save_name, is_staging)) = canonical_owner_save_name(save_path) else {
        ledger.tainted = true;
        let _ = write_ledger_atomic(asset_root, &ledger);
        return Err("non-canonical save path committed to owned store");
    };
    let owner_matches_dir = save_path
        .parent()
        .and_then(|parent| owned_world_asset_root(&parent.join(&owner_save_name)).ok())
        .and_then(|expected| dir_file_id(&expected).ok())
        .zip(dir_file_id(asset_root).ok())
        .is_some_and(|(expected_id, actual_id)| expected_id == actual_id);
    if !owner_matches_dir {
        ledger.tainted = true;
        let _ = write_ledger_atomic(asset_root, &ledger);
        return Err("cross-directory save committed to owned store");
    }
    match &ledger.world_identity {
        None => {
            ledger.world_identity = Some(OwnedLedgerWorldIdentityV1 {
                save_id: save.save_id.clone(),
                deterministic_seed: save.deterministic_seed,
                owner_save_name: owner_save_name.clone(),
            });
        }
        Some(existing) => {
            if existing.save_id != save.save_id
                || existing.deterministic_seed != save.deterministic_seed
                || !same_file_name(&existing.owner_save_name, &owner_save_name)
            {
                ledger.tainted = true;
                let _ = write_ledger_atomic(asset_root, &ledger);
                return Err("different world identity committed to owned store");
            }
        }
    }
    if ledger.generations.iter().any(|g| g.generation == generation && g.save_file_name == save_file_name) {
        return Ok(());
    }

    // Reuse previously recorded BLAKE3 digests for unchanged content-addressed
    // files after verifying their size; Step 2 always re-hashes open handles
    // before unlinking, so cached digests cannot cause a false match.
    let mut known_hashes: BTreeMap<(String, u64), String> = BTreeMap::new();
    for g in &ledger.generations {
        for a in &g.writer_assets {
            known_hashes.insert((a.relative_path.clone(), a.size_bytes), a.blake3.clone());
        }
    }

    let mut referenced_assets = Vec::with_capacity(save.assets.entries.len());
    let mut optional_referenced_assets = Vec::new();
    let mut writer_assets = Vec::new();
    let mut seen_writer = BTreeSet::new();
    for entry in &save.assets.entries {
        match entry.presence {
            AssetPresence::Required => referenced_assets.push(entry.relative_path.clone()),
            AssetPresence::Optional => optional_referenced_assets.push(entry.relative_path.clone()),
        }
        if !is_exact_gpu_checkpoint_writer_entry(entry) || !seen_writer.insert(entry.relative_path.as_str()) {
            continue;
        }
        let expected_size = entry.size_bytes.ok_or("writer asset missing size")?;
        let components = validated_normal_components(&entry.relative_path).map_err(|_| "invalid asset path")?;
        let full = walk_existing_file_direct(asset_root, &components)
            .map_err(|_| "asset traversal error")?
            .ok_or("writer asset missing on disk")?;
        let blake3 = if let Some(cached) = known_hashes.get(&(entry.relative_path.clone(), expected_size)) {
            let md = fs::symlink_metadata(full).map_err(|_| "stat failed")?;
            if is_reparse_point(&md) || !md.is_file() || md.len() != expected_size {
                return Err("cached writer asset size mismatch");
            }
            cached.clone()
        } else {
            let mut f = open_regular_direct(&full, false).map_err(|_| "open writer asset failed")?;
            let md = f.metadata().map_err(|_| "metadata failed")?;
            if !md.is_file() || md.len() != expected_size {
                return Err("writer asset size mismatch");
            }
            Blake3Digest::for_reader(&mut f).map_err(|_| "blake3 read failed")?.to_string()
        };
        writer_assets.push(OwnedLedgerAssetV1 {
            relative_path: entry.relative_path.clone(),
            blake3,
            size_bytes: expected_size,
        });
    }

    let pinned = is_staging || (save_file_name.starts_with("..") && save_file_name.contains(".phase3-staging.save-g"));
    let save_size_bytes = u64::try_from(save_bytes.len()).map_err(|_| "save length overflow")?;
    let save_blake3 = Blake3Digest::for_bytes(save_bytes).to_string();
    ledger.generations.push(OwnedLedgerGenerationV1 {
        generation,
        save_file_name: save_file_name.to_string(),
        save_blake3,
        save_size_bytes,
        pinned,
        referenced_assets,
        optional_referenced_assets,
        writer_assets,
    });
    ledger.generations.sort_by_key(|g| g.generation);
    write_ledger_atomic(asset_root, &ledger).map_err(|_| "ledger write failed")
}

fn write_ledger_atomic(asset_root: &Path, ledger: &OwnedStoreLedgerV1) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(ledger).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    alife_storage::write_atomic(asset_root.join(ASSET_LEDGER_FILE), bytes)
}

// ============================================================================
// OS Primitives: FileId, Direct Non-Reparse Opens, NTFS/Fixed-Drive Verification
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FileId {
    #[cfg(windows)]
    volume_serial: u32,
    #[cfg(windows)]
    index_high: u32,
    #[cfg(windows)]
    index_low: u32,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn is_reparse_point(md: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if md.file_attributes() & windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    md.file_type().is_symlink()
}

fn is_plain_directory(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|md| !is_reparse_point(&md) && md.is_dir())
}

fn is_plain_zero_byte_file(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|md| !is_reparse_point(&md) && md.is_file() && md.len() == 0)
}

pub(crate) fn has_no_reparse_ancestors(path: &Path) -> bool {
    verify_no_reparse_ancestors(path).is_ok()
}

fn dir_file_id(path: &Path) -> io::Result<FileId> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ, FILE_SHARE_DELETE,
            FILE_SHARE_READ, FILE_SHARE_WRITE,
        };
        let file = OpenOptions::new()
            .access_mode(FILE_GENERIC_READ)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        let md = file.metadata()?;
        if is_reparse_point(&md) || !md.is_dir() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "path is not a direct directory"));
        }
        file_id(&file)
    }
    #[cfg(unix)]
    {
        let md = fs::symlink_metadata(path)?;
        if is_reparse_point(&md) || !md.is_dir() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "path is not a direct directory"));
        }
        let file = fs::File::open(path)?;
        file_id(&file)
    }
}

fn verify_no_reparse_ancestors(path: &Path) -> io::Result<()> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir()?.join(path) };
    for ancestor in abs.ancestors() {
        if ancestor.as_os_str().is_empty() {
            continue;
        }
        match fs::symlink_metadata(ancestor) {
            Ok(md) => {
                if is_reparse_point(&md) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("path ancestor is a reparse point or symlink: {}", ancestor.display()),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn create_zero_byte_lock_file(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new().create_new(true).read(true).write(true).open(path)?;
    file.sync_all()?;
    Ok(())
}

fn open_regular_direct(path: &Path, writable: bool) -> io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    if writable {
        opts.write(true);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(O_NOFOLLOW);
    }
    let file = opts.open(path)?;
    let md = file.metadata()?;
    if is_reparse_point(&md) || !md.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "path is not a direct regular file"));
    }
    Ok(file)
}

#[cfg(unix)]
const O_NOFOLLOW: i32 = {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    {
        0x0100
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    )))]
    {
        0x20000
    }
};

fn open_zero_byte_lock_file(path: &Path) -> io::Result<(fs::File, FileId)> {
    let file = open_regular_direct(path, true)?;
    let md = file.metadata()?;
    if md.len() != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "owned checkpoint lock file must be zero bytes"));
    }
    let id = file_id(&file)?;
    Ok((file, id))
}

fn stat_zero_byte_lock_id(path: &Path) -> io::Result<FileId> {
    let file = open_regular_direct(path, false)?;
    let md = file.metadata()?;
    if md.len() != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "owned checkpoint lock file must be zero bytes"));
    }
    file_id(&file)
}

#[cfg(windows)]
fn file_info_windows(
    file: &fs::File,
) -> io::Result<windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION};
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: `file` owns a live OS handle and `info` is valid writable memory.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

#[cfg(windows)]
fn file_link_count(file: &fs::File) -> io::Result<u32> {
    Ok(file_info_windows(file)?.nNumberOfLinks)
}

fn file_id(file: &fs::File) -> io::Result<FileId> {
    #[cfg(windows)]
    {
        let info = file_info_windows(file)?;
        if info.dwVolumeSerialNumber == 0 || (info.nFileIndexHigh == 0 && info.nFileIndexLow == 0) {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "volume does not expose stable file IDs"));
        }
        Ok(FileId {
            volume_serial: info.dwVolumeSerialNumber,
            index_high: info.nFileIndexHigh,
            index_low: info.nFileIndexLow,
        })
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let md = file.metadata()?;
        Ok(FileId { dev: md.dev(), ino: md.ino() })
    }
}

#[cfg(windows)]
fn open_direct_dir(path: &Path) -> io::Result<(fs::File, FileId, String)> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    verify_no_reparse_ancestors(path)?;
    let file = OpenOptions::new()
        .access_mode(FILE_GENERIC_READ)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let md = file.metadata()?;
    if is_reparse_point(&md) || !md.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "path is not a direct directory"));
    }
    let id = file_id(&file)?;
    let final_nt = nt_final_path(&file)?;
    Ok((file, id, final_nt))
}

#[cfg(windows)]
fn nt_final_path(file: &fs::File) -> io::Result<String> {
    final_path_with_flags(
        file,
        windows_sys::Win32::Storage::FileSystem::VOLUME_NAME_NT
            | windows_sys::Win32::Storage::FileSystem::FILE_NAME_NORMALIZED,
    )
}

#[cfg(windows)]
fn dos_final_path(file: &fs::File) -> io::Result<String> {
    final_path_with_flags(
        file,
        windows_sys::Win32::Storage::FileSystem::VOLUME_NAME_DOS
            | windows_sys::Win32::Storage::FileSystem::FILE_NAME_NORMALIZED,
    )
}

#[cfg(windows)]
fn final_path_with_flags(file: &fs::File, flags: u32) -> io::Result<String> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::GetFinalPathNameByHandleW;
    let handle = file.as_raw_handle();
    // SAFETY: passing null/0 queries the required UTF-16 buffer length including NUL.
    let needed = unsafe { GetFinalPathNameByHandleW(handle, std::ptr::null_mut(), 0, flags) };
    if needed == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut buf = vec![0u16; needed as usize + 1];
    // SAFETY: `buf` is valid writable memory of length `buf.len()`.
    let written = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, flags) };
    if written == 0 || (written as usize) >= buf.len() {
        return Err(io::Error::last_os_error());
    }
    String::from_utf16(&buf[..written as usize])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-16 NT final path"))
}

#[cfg(windows)]
fn verify_local_fixed_ntfs(file: &fs::File) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{GetDriveTypeW, GetVolumeInformationByHandleW};
    const DRIVE_FIXED: u32 = 3;

    let mut serial = 0u32;
    let mut fs_name = [0u16; 64];
    // SAFETY: `file` owns a live handle; out pointers are valid writable stack memory.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            file.as_raw_handle(),
            std::ptr::null_mut(),
            0,
            &mut serial,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            fs_name.as_mut_ptr(),
            fs_name.len() as u32,
        )
    };
    if ok == 0 || serial == 0 {
        return Ok(false);
    }
    let end = fs_name.iter().position(|&c| c == 0).unwrap_or(fs_name.len());
    let Ok(fs_label) = String::from_utf16(&fs_name[..end]) else {
        return Ok(false);
    };
    if !fs_label.eq_ignore_ascii_case("NTFS") {
        return Ok(false);
    }

    let dos = dos_final_path(file)?;
    let stripped = dos.strip_prefix(r"\\?\").unwrap_or(dos.as_str());
    if stripped.starts_with(r"UNC\") || stripped.starts_with(r"\\") {
        return Ok(false);
    }
    let bytes = stripped.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'\\' {
        return Ok(false);
    }
    let drive_root: [u16; 4] = [u16::from(bytes[0]), u16::from(b':'), u16::from(b'\\'), 0];
    // SAFETY: `drive_root` is NUL-terminated UTF-16.
    let drive_type = unsafe { GetDriveTypeW(drive_root.as_ptr()) };
    Ok(drive_type == DRIVE_FIXED)
}

#[cfg(windows)]
fn nt_child_matches(parent_nt: &str, child_nt: &str, expected_leaf: &str) -> bool {
    let parent_trimmed = parent_nt.trim_end_matches('\\');
    let expected = format!(r"{parent_trimmed}\{expected_leaf}");
    child_nt.to_lowercase() == expected.to_lowercase()
}

#[cfg(windows)]
fn nt_descendant_of(parent_nt: &str, child_nt: &str) -> bool {
    let parent_lower = format!(r"{}\", parent_nt.trim_end_matches('\\').to_lowercase());
    let child_lower = child_nt.to_lowercase();
    child_lower.starts_with(&parent_lower) && child_lower.len() > parent_lower.len()
}

#[cfg(windows)]
fn open_regular_direct_exclusive_delete(path: &Path) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{DELETE, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ};
    let file = OpenOptions::new()
        .access_mode(FILE_GENERIC_READ | DELETE)
        .share_mode(0)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let md = file.metadata()?;
    if is_reparse_point(&md) || !md.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "delete target is not a direct regular file"));
    }
    Ok(file)
}

#[cfg(windows)]
fn mark_exclusive_handle_for_deletion(file: &fs::File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FileDispositionInfo, SetFileInformationByHandle, FILE_DISPOSITION_INFO,
    };
    let info = FILE_DISPOSITION_INFO { DeleteFile: true };
    // SAFETY: `file` is open with `DELETE` access and `share_mode(0)`, and
    // `info` matches the `FileDispositionInfo` ABI.
    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfo,
            std::ptr::from_ref(&info).cast(),
            std::mem::size_of::<FILE_DISPOSITION_INFO>() as u32,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

// ============================================================================
// Cooperative AssetLease & Internal In-Kernel Unlock Guard
// ============================================================================

#[derive(Debug)]
struct AssetLeaseSlot {
    #[cfg_attr(not(windows), allow(dead_code))]
    asset_root: PathBuf,
    #[cfg_attr(not(windows), allow(dead_code))]
    file: Mutex<fs::File>,
}

/// Shared cross-process reader/writer lease on an owned asset store's
/// `.gpu-checkpoint-lease.lock`. Absent on legacy shared asset roots (only
/// `NotFound` returns an inactive lease; all other errors propagate).
#[derive(Debug, Clone, Default)]
pub(crate) struct AssetLease {
    // Outside Windows the guard is held solely for its lifetime.
    #[cfg_attr(not(windows), allow(dead_code))]
    slot: Option<Arc<AssetLeaseSlot>>,
}

impl PartialEq for AssetLease {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for AssetLease {}

/// Internal RAII guard that temporarily unlocks an already-open shared lease
/// handle inside `PUBLISH_LOCK` during owned reclamation and re-locks that
/// same OS handle on `Drop` without closing or re-opening any path. If
/// restoring the shared lock ever fails, reclamation on `owner` is permanently
/// disabled.
#[cfg(windows)]
pub(crate) struct UnlockedLeaseGuard<'a> {
    owner: &'a OwnedReclaimOwner,
    guard: Option<std::sync::MutexGuard<'a, fs::File>>,
}

#[cfg(windows)]
impl Drop for UnlockedLeaseGuard<'_> {
    fn drop(&mut self) {
        if let Some(file) = self.guard.take() {
            if file.lock_shared().is_err() {
                self.owner.disable();
            }
        }
    }
}

fn open_and_lock_shared_lease(lock_path: &Path, blocking: bool) -> Result<fs::File, GameAppShellError> {
    let (file, id_before) = open_zero_byte_lock_file(lock_path)?;
    if blocking {
        file.lock_shared()?;
    } else {
        file.try_lock_shared().map_err(|e| match e {
            fs::TryLockError::WouldBlock => invalid("owned checkpoint asset lease is busy"),
            fs::TryLockError::Error(io_err) => io_err.into(),
        })?;
    }
    let id_after = stat_zero_byte_lock_id(lock_path)?;
    if id_before != id_after || file_id(&file)? != id_before || file.metadata()?.len() != 0 {
        return Err(invalid("owned checkpoint asset lease lock identity changed"));
    }
    Ok(file)
}

impl AssetLease {
    pub(crate) fn none() -> Self {
        Self { slot: None }
    }

    pub(crate) fn acquire_shared(asset_root: &Path) -> Result<Self, GameAppShellError> {
        Self::acquire_impl(asset_root, true)
    }

    pub(crate) fn try_acquire_shared(asset_root: &Path) -> Result<Self, GameAppShellError> {
        Self::acquire_impl(asset_root, false)
    }

    fn acquire_impl(asset_root: &Path, blocking: bool) -> Result<Self, GameAppShellError> {
        let raw_lock_path = asset_root.join(ASSET_LEASE_LOCK);
        match fs::symlink_metadata(raw_lock_path) {
            Ok(md) => {
                if is_reparse_point(&md) || !md.is_file() || md.len() != 0 {
                    return Err(invalid("owned checkpoint lease lock must be a plain zero-byte file"));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::none()),
            Err(e) => return Err(e.into()),
        }
        let canonical_root = fs::canonicalize(asset_root)?;
        let lock_path = canonical_root.join(ASSET_LEASE_LOCK);
        let file = open_and_lock_shared_lease(&lock_path, blocking)?;
        Ok(Self { slot: Some(Arc::new(AssetLeaseSlot { asset_root: canonical_root, file: Mutex::new(file) })) })
    }

    #[cfg(windows)]
    pub(crate) fn same_slot(&self, other: &Self) -> bool {
        match (&self.slot, &other.slot) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Temporarily unlocks this lease's open OS handle while `durable_asset_root`
    /// matches. When `require_unique` is true (used for `GpuCheckpointAssetStore`
    /// and brand-new local heads), returns `Err` if any clone exists so
    /// reclamation safely skips.
    #[cfg(windows)]
    pub(crate) fn unlock_for_owned_reclaim<'a>(
        &'a self,
        owner: &'a OwnedReclaimOwner,
        durable_asset_root: &Path,
        require_unique: bool,
    ) -> Result<UnlockedLeaseGuard<'a>, &'static str> {
        let Some(slot) = self.slot.as_ref() else {
            return Ok(UnlockedLeaseGuard { owner, guard: None });
        };
        if slot.asset_root != durable_asset_root {
            return Ok(UnlockedLeaseGuard { owner, guard: None });
        }
        if require_unique && Arc::strong_count(slot) != 1 {
            return Err("owned asset lease is shared with another handle");
        }
        let file = slot.file.try_lock().map_err(|_| "owned asset lease mutex contended or poisoned")?;
        file.unlock().map_err(|_| "failed to unlock owned asset lease")?;
        Ok(UnlockedLeaseGuard { owner, guard: Some(file) })
    }
}

// ============================================================================
// Exclusive Owned-World Reclamation Ownership (Windows Local Fixed NTFS Only)
// ============================================================================

#[derive(Debug)]
pub(crate) struct OwnedReclaimOwner {
    #[cfg(windows)]
    _owner_lock: fs::File,
    #[cfg(windows)]
    owner_lock_id: FileId,
    #[cfg(windows)]
    lease_lock: fs::File,
    #[cfg(windows)]
    lease_lock_id: FileId,
    #[cfg(windows)]
    asset_root_id: FileId,
    #[cfg(windows)]
    save_parent_id: FileId,
    #[cfg(windows)]
    disabled: AtomicBool,
    #[cfg(not(windows))]
    _unsupported: (),
}

impl OwnedReclaimOwner {
    pub(crate) fn is_disabled(&self) -> bool {
        #[cfg(windows)]
        {
            self.disabled.load(Ordering::Acquire)
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    #[cfg(windows)]
    fn disable(&self) {
        self.disabled.store(true, Ordering::Release);
    }

    /// Claims exclusive reclamation ownership for an owned world on Windows
    /// local fixed NTFS volumes only. Returns `None` on non-Windows platforms,
    /// non-NTFS/removable/network volumes, legacy shared roots, budgeted trees,
    /// reparse ancestors, or when another session holds the owner lock.
    pub(crate) fn try_claim(save_path: &Path, asset_root: &Path) -> Option<Self> {
        #[cfg(not(windows))]
        {
            let _ = (save_path, asset_root);
            None
        }
        #[cfg(windows)]
        {
            Self::try_claim_windows(save_path, asset_root)
        }
    }

    #[cfg(windows)]
    fn try_claim_windows(save_path: &Path, asset_root: &Path) -> Option<Self> {
        if alife_storage::budget_for(save_path).ok().flatten().is_some()
            || alife_storage::budget_for(asset_root).ok().flatten().is_some()
        {
            return None;
        }
        let expected_asset_root = owned_world_asset_root(save_path).ok()?;
        let canonical_expected = fs::canonicalize(&expected_asset_root).ok()?;
        let canonical_actual = fs::canonicalize(asset_root).ok()?;
        if canonical_expected != canonical_actual {
            return None;
        }
        let save_parent = save_path.parent()?;
        let (save_dir, save_parent_id, save_dir_nt) = open_direct_dir(save_parent).ok()?;
        let (asset_dir, asset_root_id, asset_root_nt) = open_direct_dir(&canonical_actual).ok()?;
        if save_parent_id == asset_root_id {
            return None;
        }
        let expected_leaf = expected_asset_root.file_name()?.to_str()?;
        if !nt_child_matches(&save_dir_nt, &asset_root_nt, expected_leaf) {
            return None;
        }
        if !verify_local_fixed_ntfs(&save_dir).ok()? || !verify_local_fixed_ntfs(&asset_dir).ok()? {
            return None;
        }

        let owner_lock_path = canonical_actual.join(ASSET_OWNER_LOCK);
        let lease_lock_path = canonical_actual.join(ASSET_LEASE_LOCK);
        let (owner_lock, owner_lock_id) = open_zero_byte_lock_file(&owner_lock_path).ok()?;
        owner_lock.try_lock().ok()?;
        let id_after = stat_zero_byte_lock_id(&owner_lock_path).ok()?;
        if owner_lock_id != id_after
            || file_id(&owner_lock).ok()? != owner_lock_id
            || !nt_child_matches(&asset_root_nt, &nt_final_path(&owner_lock).ok()?, ASSET_OWNER_LOCK)
        {
            return None;
        }

        let (lease_lock, lease_lock_id) = open_zero_byte_lock_file(&lease_lock_path).ok()?;
        if !nt_child_matches(&asset_root_nt, &nt_final_path(&lease_lock).ok()?, ASSET_LEASE_LOCK) {
            return None;
        }

        let ledger = read_ledger_direct(&canonical_actual).ok()??;
        if ledger.tainted {
            return None;
        }

        Some(Self {
            _owner_lock: owner_lock,
            owner_lock_id,
            lease_lock,
            lease_lock_id,
            asset_root_id,
            save_parent_id,
            disabled: AtomicBool::new(false),
        })
    }
}

// ============================================================================
// Fail-Closed Superseded Exact-Generation Retirement
// ============================================================================

/// Retires superseded exact `.save-g*` files and their exclusively owned
/// `gpu-brain/` files recorded in `.gpu-checkpoint-ledger.v1.json`, preserving
/// at least `current` and `published`, all genesis `.phase3-staging.save-g*`
/// saves, all sleep journals, and any active reader's assets. Best-effort and
/// fail-closed: any unexpected, contended, unrecorded, or raced state leaves
/// disk untouched without failing the already-committed save.
#[cfg(windows)]
pub(crate) fn reclaim_superseded_exact_generations(
    owner: &OwnedReclaimOwner,
    save_path: &Path,
    asset_root: &Path,
    current: &GpuLoadedSaveManifest,
    published: &GpuLoadedSaveManifest,
    current_pointer: &GpuCheckpointAuthorityPointerV1,
    published_pointer: &GpuCheckpointAuthorityPointerV1,
) {
    let _ = reclaim_inner(owner, save_path, asset_root, current, published, current_pointer, published_pointer);
}

#[cfg(windows)]
fn reclaim_inner(
    owner: &OwnedReclaimOwner,
    save_path: &Path,
    asset_root: &Path,
    current: &GpuLoadedSaveManifest,
    published: &GpuLoadedSaveManifest,
    current_pointer: &GpuCheckpointAuthorityPointerV1,
    published_pointer: &GpuCheckpointAuthorityPointerV1,
) -> Result<(), &'static str> {
    #[cfg(feature = "epoch-reader-leases")]
    {
        crate::epoch_readers::with_active_protected(asset_root, |protected| {
            reclaim_with_epoch_protection(
                owner,
                save_path,
                asset_root,
                current,
                published,
                current_pointer,
                published_pointer,
                protected,
            )
        })
    }
    #[cfg(not(feature = "epoch-reader-leases"))]
    {
        reclaim_with_epoch_protection(
            owner,
            save_path,
            asset_root,
            current,
            published,
            current_pointer,
            published_pointer,
        )
    }
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn reclaim_with_epoch_protection(
    owner: &OwnedReclaimOwner,
    save_path: &Path,
    asset_root: &Path,
    current: &GpuLoadedSaveManifest,
    published: &GpuLoadedSaveManifest,
    current_pointer: &GpuCheckpointAuthorityPointerV1,
    published_pointer: &GpuCheckpointAuthorityPointerV1,
    #[cfg(feature = "epoch-reader-leases")] protected: Option<&crate::epoch_readers::Protected<'_>>,
) -> Result<(), &'static str> {
    if owner.is_disabled() {
        return Err("owned reclaim owner disabled");
    }
    if alife_storage::budget_for(save_path).ok().flatten().is_some()
        || alife_storage::budget_for(asset_root).ok().flatten().is_some()
    {
        return Err("output budget active");
    }

    let save_parent = save_path.parent().ok_or("save path missing parent")?;
    let save_name = save_path.file_name().and_then(|n| n.to_str()).ok_or("non-UTF-8 save name")?;
    let save_stem = save_name.strip_suffix(".json").ok_or("save name must end with .json")?;
    let expected_asset_root = owned_world_asset_root(save_path).map_err(|_| "invalid owned root")?;
    let expected_asset_leaf =
        expected_asset_root.file_name().and_then(|n| n.to_str()).ok_or("invalid owned asset root name")?;

    // Pin directory handles + verify fixed local NTFS + verify parentage via NT final paths.
    let (save_dir_handle, save_dir_id, save_dir_nt) = open_direct_dir(save_parent).map_err(|_| "open save dir")?;
    let (asset_dir_handle, asset_dir_id, asset_dir_nt) = open_direct_dir(asset_root).map_err(|_| "open asset dir")?;
    if save_dir_id != owner.save_parent_id || asset_dir_id != owner.asset_root_id || save_dir_id == asset_dir_id {
        return Err("pinned directory identity mismatch");
    }
    if !nt_child_matches(&save_dir_nt, &asset_dir_nt, expected_asset_leaf) {
        return Err("asset root parentage mismatch");
    }
    if !verify_local_fixed_ntfs(&save_dir_handle).unwrap_or(false)
        || !verify_local_fixed_ntfs(&asset_dir_handle).unwrap_or(false)
    {
        return Err("non-NTFS or non-fixed volume");
    }

    // Re-verify owner and lease lock identities inside pinned asset_root (read-only).
    let owner_lock_check =
        open_regular_direct(&asset_root.join(ASSET_OWNER_LOCK), false).map_err(|_| "owner lock check")?;
    let lease_lock_check =
        open_regular_direct(&asset_root.join(ASSET_LEASE_LOCK), false).map_err(|_| "lease lock check")?;
    if owner_lock_check.metadata().map_err(|_| "owner lock md")?.len() != 0
        || lease_lock_check.metadata().map_err(|_| "lease lock md")?.len() != 0
        || file_id(&owner_lock_check).map_err(|_| "owner lock id")? != owner.owner_lock_id
        || file_id(&lease_lock_check).map_err(|_| "lease lock id")? != owner.lease_lock_id
        || !nt_child_matches(&asset_dir_nt, &nt_final_path(&owner_lock_check).map_err(|_| "nt path")?, ASSET_OWNER_LOCK)
        || !nt_child_matches(&asset_dir_nt, &nt_final_path(&lease_lock_check).map_err(|_| "nt path")?, ASSET_LEASE_LOCK)
    {
        return Err("lock identity or parentage changed");
    }
    drop((owner_lock_check, lease_lock_check));

    // Acquire exclusive asset lease non-blockingly (deadlock-free under PUBLISH_LOCK).
    if owner.lease_lock.try_lock().is_err() {
        return Err("active reader or writer lease held");
    }
    struct LeaseUnlock<'a>(&'a fs::File);
    impl Drop for LeaseUnlock<'_> {
        fn drop(&mut self) {
            let _ = self.0.unlock();
        }
    }
    let _lease_unlock = LeaseUnlock(&owner.lease_lock);

    // Re-verify lease handle identity after acquiring exclusive lock.
    if file_id(&owner.lease_lock).map_err(|_| "lease handle id")? != owner.lease_lock_id {
        return Err("lease handle changed");
    }

    // Pin gpu-brain directory handle inside pinned asset_root.
    let gpu_brain_dir = asset_root.join("gpu-brain");
    let (gpu_dir_handle, gpu_dir_id, gpu_dir_nt) = match open_direct_dir(&gpu_brain_dir) {
        Ok(v) => v,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err("gpu-brain is not a plain directory"),
    };
    if !nt_child_matches(&asset_dir_nt, &gpu_dir_nt, "gpu-brain") {
        return Err("gpu-brain parentage mismatch");
    }
    verify_owned_asset_root_contents(asset_root, &gpu_brain_dir, gpu_dir_id)?;

    // Load and validate the BLAKE3 provenance ledger.
    let ledger_path = asset_root.join(ASSET_LEDGER_FILE);
    let ledger_file = open_regular_direct(&ledger_path, false).map_err(|_| "open ledger")?;
    if !nt_child_matches(&asset_dir_nt, &nt_final_path(&ledger_file).map_err(|_| "ledger nt path")?, ASSET_LEDGER_FILE)
    {
        return Err("ledger parentage mismatch");
    }
    drop(ledger_file);
    let mut ledger = read_ledger_direct(asset_root).map_err(|_| "invalid ledger")?.ok_or("missing ledger")?;
    if ledger.tainted || !ledger.matches_world(&published.save.save_id, published.save.deterministic_seed, save_name) {
        return Err("ledger tainted or world identity mismatch");
    }

    // Determine exact-save generation floor from `current_pointer.save.file_name`
    // (NOT pointer.generation, which may be higher after journal-only updates).
    let prev_save_gen =
        parse_any_save_generation(&current_pointer.save.file_name).ok_or("unparseable current save gen")?;
    let published_save_gen =
        parse_any_save_generation(&published_pointer.save.file_name).ok_or("unparseable published save gen")?;
    if published_save_gen <= prev_save_gen {
        return Ok(());
    }

    // Verify public save pointer parentage and pin active save/journal artifacts by FileId.
    let mut keep_save_ids = BTreeSet::new();
    let mut already_verified_save_ids = BTreeSet::new();
    let mut persistent_keep_ids = BTreeSet::new();
    let save_file_handle = open_regular_direct(save_path, false).map_err(|_| "open save pointer")?;
    if !nt_child_matches(&save_dir_nt, &nt_final_path(&save_file_handle).map_err(|_| "save nt")?, save_name) {
        return Err("save pointer parentage mismatch");
    }
    let save_pointer_id = file_id(&save_file_handle).map_err(|_| "save pointer id")?;
    keep_save_ids.insert(save_pointer_id);
    drop(save_file_handle);

    for (artifact_name, is_save) in [
        (current_pointer.save.file_name.as_str(), true),
        (current_pointer.journal.file_name.as_str(), false),
        (published_pointer.save.file_name.as_str(), true),
        (published_pointer.journal.file_name.as_str(), false),
    ] {
        let f = open_regular_direct(&save_parent.join(artifact_name), false).map_err(|_| "open kept artifact")?;
        if !nt_child_matches(&save_dir_nt, &nt_final_path(&f).map_err(|_| "artifact nt")?, artifact_name) {
            return Err("kept artifact parentage mismatch");
        }
        let id = file_id(&f).map_err(|_| "kept artifact id")?;
        keep_save_ids.insert(id);
        if is_save {
            already_verified_save_ids.insert(id);
        }
    }

    // Resolve every asset referenced by `published` and `current` to its OS FileId
    // inside the pinned `asset_root`. Absent `AssetPresence::Optional` entries are
    // skipped when `NotFound` while still pinning if present on disk and failing
    // closed on any traversal/reparse error.
    for entry in published.save.assets.entries.iter().chain(&current.save.assets.entries) {
        let optional = entry.presence == AssetPresence::Optional;
        if let Some(id) = resolve_asset_file_id_under_pinned(asset_root, &asset_dir_nt, &entry.relative_path, optional)?
        {
            persistent_keep_ids.insert(id);
        }
    }

    // Select up to MAX_RETIRED_GENERATIONS_PER_COMMIT oldest eligible ledger entries.
    let mut eligible_indices: Vec<usize> = ledger
        .generations
        .iter()
        .enumerate()
        .filter(|(_, g)| !g.pinned && g.generation < prev_save_gen)
        .map(|(idx, _)| idx)
        .collect();
    eligible_indices.sort_by_key(|&idx| ledger.generations[idx].generation);
    if eligible_indices.is_empty() {
        return Ok(());
    }
    let selected_indices: Vec<usize> =
        eligible_indices.iter().copied().take(MAX_RETIRED_GENERATIONS_PER_COMMIT).collect();
    let selected_names: BTreeSet<&str> =
        selected_indices.iter().map(|&idx| ledger.generations[idx].save_file_name.as_str()).collect();

    // Scan save_parent strictly: prove every sibling/subdir/save-g* safe and
    // pin genesis, deferred, and unrecorded saves into keep_save_ids & persistent_keep_ids
    // (skipping redundant BLAKE3 re-hashing of `current`/`published` already verified).
    let initial_parent_names = scan_save_parent_strict(
        save_parent,
        &save_dir_nt,
        save_name,
        save_stem,
        save_pointer_id,
        asset_dir_id,
        asset_root,
        &asset_dir_nt,
        prev_save_gen,
        &ledger,
        &selected_names,
        &already_verified_save_ids,
        &mut keep_save_ids,
        &mut persistent_keep_ids,
    )?;

    // Also pin assets held by in-memory `epoch_readers` leases into `keep_ids`
    // (kept separate from `persistent_keep_ids` so Step 2 preserves the ledger
    // entry to clean transient epoch-pinned assets on a later commit).
    #[cfg_attr(not(feature = "epoch-reader-leases"), allow(unused_mut))]
    let mut keep_ids = persistent_keep_ids.clone();
    #[cfg(feature = "epoch-reader-leases")]
    if let Some(protected) = protected {
        for rel in protected.paths() {
            let optional = !is_gpu_brain_first_component(rel);
            if let Some(id) = resolve_asset_file_id_under_pinned(asset_root, &asset_dir_nt, rel, optional)? {
                keep_ids.insert(id);
            }
        }
    }

    // Re-verify save_parent entry set immediately before Step 1 (closes scan-to-unlink gap).
    let rechecked_names = list_directory_names(save_parent)?;
    if rechecked_names != initial_parent_names {
        return Err("save_parent changed during retirement preparation");
    }

    // Step 1: Unlink selected retired `.save-g*` files BEFORE any `gpu-brain/` file.
    // If ANY selected generation returns `Skipped`, abort Step 2 immediately so no
    // shared `gpu-brain/` file can ever be exposed while a skipped `.save-g*` remains
    // on disk. Any earlier unlinked generation remains in the ledger and finishes
    // Step 2 on the next clean commit.
    let mut step1_completed = Vec::new();
    for &idx in &selected_indices {
        let entry = &ledger.generations[idx];
        let path = save_parent.join(&entry.save_file_name);
        match unlink_ledger_verified_file(
            &path,
            &save_dir_nt,
            &entry.save_file_name,
            entry.save_size_bytes,
            &entry.save_blake3,
            &keep_save_ids,
        ) {
            UnlinkStatus::Unlinked | UnlinkStatus::AlreadyAbsent => {
                step1_completed.push(idx);
            }
            UnlinkStatus::Skipped => {
                return Ok(());
            }
        }
    }
    if step1_completed.is_empty() {
        return Ok(());
    }

    // Step 2: Unlink unreferenced `writer_assets` for generations whose Step 1 succeeded.
    let mut asset_status: BTreeMap<String, bool> = BTreeMap::new();
    for &idx in &step1_completed {
        for asset in &ledger.generations[idx].writer_assets {
            if asset_status.contains_key(&asset.relative_path) {
                continue;
            }
            let Some(leaf) = asset.relative_path.strip_prefix("gpu-brain/") else {
                asset_status.insert(asset.relative_path.clone(), false);
                continue;
            };
            let path = gpu_brain_dir.join(leaf);
            let done =
                match unlink_ledger_verified_file(&path, &gpu_dir_nt, leaf, asset.size_bytes, &asset.blake3, &keep_ids)
                {
                    UnlinkStatus::Unlinked | UnlinkStatus::AlreadyAbsent => true,
                    UnlinkStatus::Skipped => {
                        // If the file is kept by an on-disk save (`persistent_keep_ids`),
                        // this retired generation no longer owns any pending deletion for
                        // it; if kept only by a transient `epoch_readers` lease or sharing
                        // contention, keep the ledger entry so the next commit retries.
                        open_regular_direct(&path, false)
                            .and_then(|f| file_id(&f))
                            .is_ok_and(|id| persistent_keep_ids.contains(&id))
                    }
                };
            asset_status.insert(asset.relative_path.clone(), done);
        }
    }

    // Remove from ledger ONLY generations whose Step 1 succeeded AND every
    // writer_asset is unlinked, absent, or still live in keep_ids.
    let mut remove_indices = BTreeSet::new();
    for &idx in &step1_completed {
        let all_done = ledger.generations[idx]
            .writer_assets
            .iter()
            .all(|a| asset_status.get(&a.relative_path).copied().unwrap_or(false));
        if all_done {
            remove_indices.insert(idx);
        }
    }
    if !remove_indices.is_empty() {
        let mut i = 0usize;
        ledger.generations.retain(|_| {
            let keep = !remove_indices.contains(&i);
            i += 1;
            keep
        });
        let _ = write_ledger_atomic(asset_root, &ledger);
    }

    // Keep pinned directory handles alive across the entire unlink pass.
    drop((gpu_dir_handle, asset_dir_handle, save_dir_handle));
    Ok(())
}

#[cfg(windows)]
enum UnlinkStatus {
    Unlinked,
    AlreadyAbsent,
    Skipped,
}

#[cfg(windows)]
fn unlink_ledger_verified_file(
    path: &Path,
    pinned_parent_nt: &str,
    expected_leaf: &str,
    expected_size: u64,
    expected_blake3_hex: &str,
    protected_ids: &BTreeSet<FileId>,
) -> UnlinkStatus {
    let Ok(expected_digest) = expected_blake3_hex.parse::<Blake3Digest>() else {
        return UnlinkStatus::Skipped;
    };
    let mut file = match open_regular_direct_exclusive_delete(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return UnlinkStatus::AlreadyAbsent,
        Err(_) => return UnlinkStatus::Skipped,
    };
    let Ok(actual_nt) = nt_final_path(&file) else {
        return UnlinkStatus::Skipped;
    };
    if !nt_child_matches(pinned_parent_nt, &actual_nt, expected_leaf) {
        return UnlinkStatus::Skipped;
    }
    if file_link_count(&file).unwrap_or(0) != 1 {
        return UnlinkStatus::Skipped;
    }
    let Ok(id) = file_id(&file) else {
        return UnlinkStatus::Skipped;
    };
    if protected_ids.contains(&id) {
        return UnlinkStatus::Skipped;
    }
    let Ok(md) = file.metadata() else {
        return UnlinkStatus::Skipped;
    };
    if md.len() != expected_size {
        return UnlinkStatus::Skipped;
    }
    if file.seek(SeekFrom::Start(0)).is_err() {
        return UnlinkStatus::Skipped;
    }
    let Ok(actual_digest) = Blake3Digest::for_reader(&mut file) else {
        return UnlinkStatus::Skipped;
    };
    if actual_digest != expected_digest {
        return UnlinkStatus::Skipped;
    }
    if mark_exclusive_handle_for_deletion(&file).is_err() {
        return UnlinkStatus::Skipped;
    }
    drop(file);
    UnlinkStatus::Unlinked
}

#[cfg(all(windows, feature = "epoch-reader-leases"))]
fn is_gpu_brain_first_component(relative_path: &str) -> bool {
    validated_normal_components(relative_path)
        .ok()
        .and_then(|parts| parts.first().copied())
        .and_then(|first| first.to_str())
        .is_some_and(|first| first.eq_ignore_ascii_case("gpu-brain"))
}

#[cfg(windows)]
fn resolve_asset_file_id_under_pinned(
    asset_root: &Path,
    asset_root_nt: &str,
    relative_path: &str,
    optional: bool,
) -> Result<Option<FileId>, &'static str> {
    let components = validated_normal_components(relative_path).map_err(|_| "invalid asset path")?;
    let Some(full) = walk_existing_file_direct(asset_root, &components).map_err(|_| "asset traversal failed")? else {
        return if optional { Ok(None) } else { Err("required kept asset missing") };
    };
    let file = open_regular_direct(&full, false).map_err(|_| "open kept asset failed")?;
    let actual_nt = nt_final_path(&file).map_err(|_| "kept asset nt path failed")?;
    if !nt_descendant_of(asset_root_nt, &actual_nt) {
        return Err("kept asset escaped pinned asset_root");
    }
    file_id(&file).map(Some).map_err(|_| "kept asset file id failed")
}

#[cfg(windows)]
fn verify_owned_asset_root_contents(
    asset_root: &Path,
    gpu_brain_dir: &Path,
    expected_gpu_dir_id: FileId,
) -> Result<(), &'static str> {
    let entries = fs::read_dir(asset_root).map_err(|_| "read asset_root")?;
    for item in entries {
        let item = item.map_err(|_| "read asset_root entry")?;
        let name = item.file_name();
        let Some(name) = name.to_str() else {
            return Err("non-UTF-8 entry in owned asset_root");
        };
        let path = item.path();
        let md = fs::symlink_metadata(&path).map_err(|_| "stat asset_root entry")?;
        if is_reparse_point(&md) {
            return Err("reparse point in owned asset_root");
        }
        if same_file_name(name, ASSET_OWNER_LOCK) || same_file_name(name, ASSET_LEASE_LOCK) {
            if !md.is_file() || md.len() != 0 {
                return Err("malformed lock file in owned asset_root");
            }
        } else if same_file_name(name, ASSET_LEDGER_FILE) {
            if !md.is_file() {
                return Err("ledger is not a file");
            }
        } else if same_file_name(name, "gpu-brain") {
            if !md.is_dir() {
                return Err("gpu-brain is not a directory");
            }
            let (_, id, _) = open_direct_dir(&path).map_err(|_| "reopen gpu-brain")?;
            if id != expected_gpu_dir_id {
                return Err("gpu-brain directory identity mismatch");
            }
        } else if same_file_name(name, "assets") {
            if !md.is_dir() {
                return Err("assets is not a directory");
            }
        } else {
            return Err("unexpected entry in owned asset_root");
        }
    }

    let gpu_entries = fs::read_dir(gpu_brain_dir).map_err(|_| "read gpu-brain")?;
    for item in gpu_entries {
        let item = item.map_err(|_| "read gpu-brain entry")?;
        let name = item.file_name();
        let Some(name) = name.to_str() else {
            return Err("non-UTF-8 entry in gpu-brain");
        };
        let md = fs::symlink_metadata(item.path()).map_err(|_| "stat gpu-brain entry")?;
        if is_reparse_point(&md) || !md.is_file() || !is_gpu_brain_file_name(name) {
            return Err("unexpected or temporary entry in gpu-brain");
        }
    }
    Ok(())
}

#[cfg(windows)]
fn list_directory_names(dir: &Path) -> Result<BTreeSet<String>, &'static str> {
    let mut names = BTreeSet::new();
    for item in fs::read_dir(dir).map_err(|_| "read save_parent")? {
        let item = item.map_err(|_| "read save_parent entry")?;
        let name = item.file_name().into_string().map_err(|_| "non-UTF-8 save_parent entry")?;
        names.insert(name);
    }
    Ok(names)
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn scan_save_parent_strict(
    save_parent: &Path,
    save_dir_nt: &str,
    save_name: &str,
    save_stem: &str,
    save_pointer_id: FileId,
    asset_root_id: FileId,
    asset_root: &Path,
    asset_dir_nt: &str,
    prev_save_gen: u64,
    ledger: &OwnedStoreLedgerV1,
    selected_names: &BTreeSet<&str>,
    already_verified_save_ids: &BTreeSet<FileId>,
    keep_save_ids: &mut BTreeSet<FileId>,
    keep_ids: &mut BTreeSet<FileId>,
) -> Result<BTreeSet<String>, &'static str> {
    let mut raw_names = BTreeSet::new();
    let mut dir_entries: Vec<(String, PathBuf, fs::Metadata)> = Vec::new();
    for item in fs::read_dir(save_parent).map_err(|_| "read save_parent")? {
        let item = item.map_err(|_| "read save_parent entry")?;
        let name = item.file_name().into_string().map_err(|_| "non-UTF-8 entry in save_parent")?;
        let path = item.path();
        let md = fs::symlink_metadata(&path).map_err(|_| "stat save_parent entry")?;
        if is_reparse_point(&md) {
            return Err("reparse point in save_parent");
        }
        raw_names.insert(name.clone());
        dir_entries.push((name, path, md));
    }

    // Pass 1: Identify verified UX settings JSON files and verified independent
    // sibling `.json` worlds (each MUST have its own distinct initialized owned
    // store with an untainted matching ledger).
    let mut verified_sibling_worlds: BTreeSet<String> = BTreeSet::new(); // lowercase full `.json` name
    let mut verified_sibling_stems: BTreeSet<String> = BTreeSet::new(); // lowercase stem
    let mut verified_ux_settings_files: BTreeSet<String> = BTreeSet::new(); // lowercase full `.json` name

    for (name, path, md) in &dir_entries {
        if !md.is_file() {
            continue;
        }
        if same_file_name(name, save_name) {
            let id = open_regular_direct(path, false)
                .and_then(|f| file_id(&f))
                .map_err(|_| "stat save pointer collision")?;
            if id != save_pointer_id {
                return Err("case-variant save pointer collision in save_parent");
            }
            continue;
        }
        if name.starts_with('.') {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".headless.json") {
            // Validated in Pass 2 after all sibling world stems are classified.
            continue;
        }
        if let Some(stem) = lower.strip_suffix(".json") {
            if stem == save_stem.to_ascii_lowercase() {
                return Err("same-stem file collision in save_parent");
            }
            if is_verified_ux_settings_json(path) {
                verified_ux_settings_files.insert(lower);
                continue;
            }
            if is_verified_independent_sibling_world(save_parent, save_dir_nt, name, path, asset_root_id) {
                verified_sibling_stems.insert(stem.to_string());
                verified_sibling_worlds.insert(lower);
                continue;
            }
            return Err("unverified sibling JSON file in save_parent");
        }
    }

    // Pass 2: Validate every directory and file in `save_parent`.
    let self_stem_lower = save_stem.to_ascii_lowercase();
    let self_name_lower = save_name.to_ascii_lowercase();

    for (name, path, md) in &dir_entries {
        let lower = name.to_ascii_lowercase();
        if md.is_dir() {
            if matches!(lower.as_str(), "world-slots" | "config" | "founder-breeds" | "field-photographs") {
                continue;
            }
            if let Some(hidden_stem) =
                lower.strip_prefix('.').and_then(|s| s.strip_suffix(".assets").or_else(|| s.strip_suffix(".lineage")))
            {
                if hidden_stem == self_stem_lower || verified_sibling_stems.contains(hidden_stem) {
                    continue;
                }
            }
            return Err("unexpected subdirectory in save_parent");
        }
        if !md.is_file() {
            return Err("non-regular entry in save_parent");
        }
        if lower == self_name_lower {
            continue;
        }
        if lower == PUBLISH_LOCK {
            if md.len() != 0 {
                return Err("non-empty publish lock");
            }
            continue;
        }
        if let Some(stem) = lower.strip_suffix(".stop") {
            if (stem == self_stem_lower || verified_sibling_stems.contains(stem)) && is_verified_stop_sentinel(path) {
                continue;
            }
            return Err("unexpected or invalid stop file");
        }
        if let Some(stem) = lower.strip_suffix(".headless.json") {
            if (stem == self_stem_lower || verified_sibling_stems.contains(stem))
                && is_verified_headless_receipt_json(path)
            {
                continue;
            }
            return Err("unexpected or invalid headless receipt JSON");
        }
        if verified_ux_settings_files.contains(&lower) || verified_sibling_worlds.contains(&lower) {
            continue;
        }
        if let Some(base_json) = lower.strip_suffix(".lock") {
            if verified_ux_settings_files.contains(base_json) && md.len() == 0 {
                continue;
            }
            return Err("unexpected lock file in save_parent");
        }
        if is_verified_invalid_ux_backup(name, path, &verified_ux_settings_files) {
            continue;
        }

        // Reject any non-hidden file sharing self's case-folded stem (e.g., island.bak).
        if !name.starts_with('.') {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                if stem.eq_ignore_ascii_case(save_stem) {
                    return Err("same-stem non-json collision in save_parent");
                }
            }
            return Err("unexpected file in save_parent");
        }

        // Hidden dot-files: classify strictly as this world's authority artifacts or
        // a positively verified independent sibling's authority artifacts.
        if let Some((owner_base, is_staging, kind, gen_num)) = parse_authority_artifact_name(name) {
            let owner_lower = owner_base.to_ascii_lowercase();
            if owner_lower == self_name_lower {
                match kind {
                    AuthorityArtifactKind::SleepJournal => {
                        // Sleep journals are always retained.
                        continue;
                    }
                    AuthorityArtifactKind::Save => {
                        if !is_staging && gen_num < prev_save_gen && selected_names.contains(name.as_str()) {
                            // Selected for Step 1/Step 2 retirement (verified by ledger BLAKE3).
                            continue;
                        }
                        // Genesis `.phase3-staging.save-g*` and retained `.save-g*`
                        // (current, published, deferred batch, or unrecorded):
                        // pin save + all its assets into keep_save_ids & keep_ids!
                        pin_retained_save_artifact(
                            path,
                            save_dir_nt,
                            name,
                            asset_root,
                            asset_dir_nt,
                            ledger,
                            already_verified_save_ids,
                            keep_save_ids,
                            keep_ids,
                        )?;
                        continue;
                    }
                }
            }
            if verified_sibling_worlds.contains(&owner_lower) {
                continue;
            }
            return Err("unowned authority artifact in save_parent");
        }

        // Legacy sidecar sleep journal for a verified sibling only (never skip unknown `.save-g*`).
        if let Some(sib_base) = lower.strip_prefix('.').and_then(|s| s.strip_suffix(".sleep-journal-v2.json")) {
            if sib_base == self_name_lower || verified_sibling_worlds.contains(sib_base) {
                continue;
            }
        }

        return Err("unexpected hidden file in save_parent");
    }

    Ok(raw_names)
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn pin_retained_save_artifact(
    path: &Path,
    save_dir_nt: &str,
    file_name: &str,
    asset_root: &Path,
    asset_dir_nt: &str,
    ledger: &OwnedStoreLedgerV1,
    already_verified_save_ids: &BTreeSet<FileId>,
    keep_save_ids: &mut BTreeSet<FileId>,
    keep_ids: &mut BTreeSet<FileId>,
) -> Result<(), &'static str> {
    let mut file = open_regular_direct(path, false).map_err(|_| "open retained save")?;
    if !nt_child_matches(save_dir_nt, &nt_final_path(&file).map_err(|_| "retained save nt")?, file_name) {
        return Err("retained save parentage mismatch");
    }
    let id = file_id(&file).map_err(|_| "retained save id")?;
    keep_save_ids.insert(id);
    // `current` and `published` were already verified in memory and had all their
    // assets pinned into `keep_ids`, so skip redundant full-save BLAKE3 hashing.
    if already_verified_save_ids.contains(&id) {
        return Ok(());
    }

    // Fast cryptographically verified path via BLAKE3 ledger entry.
    if let Some(entry) = ledger.generations.iter().find(|g| same_file_name(&g.save_file_name, file_name)) {
        if let Ok(expected_digest) = entry.save_blake3.parse::<Blake3Digest>() {
            let md = file.metadata().map_err(|_| "retained save md")?;
            if md.len() == entry.save_size_bytes {
                let actual = Blake3Digest::for_reader(&mut file).map_err(|_| "retained save blake3")?;
                if actual == expected_digest {
                    for rel in &entry.referenced_assets {
                        if let Some(asset_id) =
                            resolve_asset_file_id_under_pinned(asset_root, asset_dir_nt, rel, false)?
                        {
                            keep_ids.insert(asset_id);
                        }
                    }
                    for rel in &entry.optional_referenced_assets {
                        if let Some(asset_id) = resolve_asset_file_id_under_pinned(asset_root, asset_dir_nt, rel, true)?
                        {
                            keep_ids.insert(asset_id);
                        }
                    }
                    return Ok(());
                }
            }
        }
        return Err("retained save ledger digest mismatch");
    }

    // Fallback for unrecorded retained saves (e.g., manual genesis or backup):
    // verify filename FNV-1a digest, decode PortableSaveFile, and pin all assets.
    file.seek(SeekFrom::Start(0)).map_err(|_| "seek retained save")?;
    let mut bytes = Vec::new();
    io::Read::read_to_end(&mut file, &mut bytes).map_err(|_| "read retained save")?;
    let expected_hex = parse_save_artifact_hex(file_name).ok_or("invalid retained save filename")?;
    let actual = alife_world::persistence::PortableAssetDigest::for_bytes(&bytes);
    if actual.0.strip_prefix("fnv1a64:").is_none_or(|h| !h.eq_ignore_ascii_case(expected_hex)) {
        return Err("retained save filename digest mismatch");
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| "retained save non-utf8")?;
    let save = PortableSaveFile::from_json_str(text).map_err(|_| "retained save decode failed")?;
    for entry in &save.assets.entries {
        let optional = entry.presence == AssetPresence::Optional;
        if let Some(asset_id) =
            resolve_asset_file_id_under_pinned(asset_root, asset_dir_nt, &entry.relative_path, optional)?
        {
            keep_ids.insert(asset_id);
        }
    }
    Ok(())
}

#[cfg(windows)]
fn is_verified_stop_sentinel(path: &Path) -> bool {
    let Ok(mut file) = open_regular_direct(path, false) else {
        return false;
    };
    let Ok(md) = file.metadata() else {
        return false;
    };
    if md.len() > 4096 {
        return false;
    }
    if md.len() == 0 {
        return true;
    }
    let mut bytes = Vec::new();
    if io::Read::read_to_end(&mut file, &mut bytes).is_err() {
        return false;
    }
    let trimmed = bytes.iter().skip_while(|b| b.is_ascii_whitespace()).copied().next();
    trimmed != Some(b'{')
}

#[cfg(windows)]
fn is_verified_invalid_ux_backup(name: &str, path: &Path, verified_ux_settings_files: &BTreeSet<String>) -> bool {
    let Some((base, rest)) = name.split_once(".invalid-") else {
        return false;
    };
    if !verified_ux_settings_files.contains(&base.to_ascii_lowercase()) {
        return false;
    }
    let hex = match rest.split_once('.') {
        Some((h, suffix)) => {
            if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            h
        }
        None => rest,
    };
    let Ok(expected_digest) = hex.parse::<Blake3Digest>() else {
        return false;
    };
    let Ok(mut file) = open_regular_direct(path, false) else {
        return false;
    };
    let Ok(md) = file.metadata() else {
        return false;
    };
    if md.len() > 4 * 1024 * 1024 {
        return false;
    }
    let mut bytes = Vec::new();
    if io::Read::read_to_end(&mut file, &mut bytes).is_err() {
        return false;
    }
    if Blake3Digest::for_bytes(&bytes) != expected_digest {
        return false;
    }
    if let Ok(serde_json::Value::Object(obj)) = serde_json::from_slice::<serde_json::Value>(&bytes) {
        if obj.contains_key("gpu_checkpoint_authority") || obj.contains_key("creatures") || obj.contains_key("assets") {
            return false;
        }
    }
    true
}

#[cfg(windows)]
fn is_verified_ux_settings_json(path: &Path) -> bool {
    let Ok(mut file) = open_regular_direct(path, false) else {
        return false;
    };
    let Ok(md) = file.metadata() else {
        return false;
    };
    if md.len() > 4 * 1024 * 1024 {
        return false;
    }
    let mut bytes = Vec::new();
    if io::Read::read_to_end(&mut file, &mut bytes).is_err() {
        return false;
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.get("schema").and_then(|v| v.as_str()) == Some(FVR05_PRODUCTION_UX_SCHEMA)
        && obj.get("schema_version").and_then(|v| v.as_u64()) == Some(1)
        && !obj.contains_key("gpu_checkpoint_authority")
        && !obj.contains_key("creatures")
        && !obj.contains_key("assets")
}

#[cfg(windows)]
fn is_verified_headless_receipt_json(path: &Path) -> bool {
    let Ok(mut file) = open_regular_direct(path, false) else {
        return false;
    };
    let Ok(md) = file.metadata() else {
        return false;
    };
    if md.len() > 256 * 1024 {
        return false;
    }
    let mut bytes = Vec::new();
    if io::Read::read_to_end(&mut file, &mut bytes).is_err() {
        return false;
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.get("mode").and_then(|v| v.as_str()) == Some("headless-max")
        && obj.get("checkpoint_verified").and_then(|v| v.as_bool()) == Some(true)
        && !obj.contains_key("gpu_checkpoint_authority")
        && !obj.contains_key("creatures")
        && !obj.contains_key("assets")
}

#[cfg(windows)]
fn is_verified_independent_sibling_world(
    save_parent: &Path,
    save_dir_nt: &str,
    sib_name: &str,
    sib_path: &Path,
    self_asset_root_id: FileId,
) -> bool {
    let Ok(sib_asset_root) = owned_world_asset_root(sib_path) else {
        return false;
    };
    if !is_owned_store_directory(&sib_asset_root) {
        return false;
    }
    let Some(sib_asset_leaf) = sib_asset_root.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let Ok((_, sib_asset_id, sib_asset_nt)) = open_direct_dir(&sib_asset_root) else {
        return false;
    };
    if sib_asset_id == self_asset_root_id || !nt_child_matches(save_dir_nt, &sib_asset_nt, sib_asset_leaf) {
        return false;
    }
    let Ok(Some(sib_ledger)) = read_ledger_direct(&sib_asset_root) else {
        return false;
    };
    if sib_ledger.tainted {
        return false;
    }
    let Some(sib_id) = &sib_ledger.world_identity else {
        return false;
    };
    if !same_file_name(&sib_id.owner_save_name, sib_name) {
        return false;
    }

    let Ok(mut file) = open_regular_direct(sib_path, false) else {
        return false;
    };
    let mut bytes = Vec::new();
    if io::Read::read_to_end(&mut file, &mut bytes).is_err() {
        return false;
    }
    let Ok(Some(pointer)) = parse_authority_pointer(&bytes) else {
        return false;
    };
    if pointer.validate().is_err() {
        return false;
    }
    if !sib_ledger.generations.iter().any(|g| same_file_name(&g.save_file_name, &pointer.save.file_name)) {
        return false;
    }
    // Sibling pointer artifacts must strictly belong to sibling's own prefix.
    let sib_lower = sib_name.to_ascii_lowercase();
    for artifact in [&pointer.save.file_name, &pointer.journal.file_name] {
        let Some((base, _, _, _)) = parse_authority_artifact_name(artifact) else {
            return false;
        };
        if base.to_ascii_lowercase() != sib_lower {
            return false;
        }
        if !save_parent.join(artifact).is_file() {
            return false;
        }
    }
    // Check sibling's save_id / deterministic_seed match its own ledger.
    #[derive(Deserialize)]
    struct WorldHeader {
        save_id: String,
        deterministic_seed: u64,
    }
    let Ok(header) = serde_json::from_slice::<WorldHeader>(&bytes) else {
        return false;
    };
    sib_id.save_id == header.save_id && sib_id.deterministic_seed == header.deterministic_seed
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthorityArtifactKind {
    Save,
    SleepJournal,
}

#[cfg(windows)]
fn parse_authority_artifact_name(name: &str) -> Option<(&str, bool, AuthorityArtifactKind, u64)> {
    if !reserved_publication_name(Path::new(name)) {
        return None;
    }
    let stem = name.strip_prefix('.')?.strip_suffix(".json")?;
    let (base, tag) = stem.rsplit_once('.')?;
    let (kind, rest) = if let Some(rest) = tag.strip_prefix("save-g") {
        (AuthorityArtifactKind::Save, rest)
    } else {
        let rest = tag.strip_prefix("sleep-journal-v2-g")?;
        (AuthorityArtifactKind::SleepJournal, rest)
    };
    let (gen_str, hex) = rest.split_once('-')?;
    if gen_str.len() != 20
        || !gen_str.bytes().all(|b| b.is_ascii_digit())
        || hex.len() != 16
        || !hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    let gen_num = gen_str.parse::<u64>().ok()?;
    if let Some(inner) = base.strip_prefix('.').and_then(|s| s.strip_suffix(".phase3-staging")) {
        if !inner.is_empty() {
            return Some((inner, true, kind, gen_num));
        }
        return None;
    }
    if base.is_empty() {
        return None;
    }
    Some((base, false, kind, gen_num))
}

#[cfg(windows)]
pub(super) fn parse_any_save_generation(file_name: &str) -> Option<u64> {
    let (_, _, kind, gen_num) = parse_authority_artifact_name(file_name)?;
    (kind == AuthorityArtifactKind::Save).then_some(gen_num)
}

#[cfg(windows)]
fn parse_save_artifact_hex(file_name: &str) -> Option<&str> {
    let stem = file_name.strip_prefix('.')?.strip_suffix(".json")?;
    let (_, tag) = stem.rsplit_once('.')?;
    let rest = tag.strip_prefix("save-g")?;
    let (_, hex) = rest.split_once('-')?;
    (hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hex)
}

fn is_gpu_brain_relative_path(rel: &str) -> bool {
    rel.strip_prefix("gpu-brain/").is_some_and(is_gpu_brain_file_name)
}

fn is_gpu_brain_file_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".json") else {
        return false;
    };
    let Some((kind, suffix)) = stem.rsplit_once('-') else {
        return false;
    };
    !kind.is_empty()
        && kind.len() <= 48
        && kind.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && suffix.len() == 16
        && suffix.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn same_file_name(a: &str, b: &str) -> bool {
    if cfg!(windows) {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use crate::GpuSleepTransactionJournalV2;
    use crate::{GpuCheckpointAssetStore, GpuDurableSaveManifest, GpuLoadedSaveManifest};
    use alife_core::{BrainScaleTier, Vec3f};
    use alife_world::{
        persistence::{AssetKind, AssetManifestEntry, AssetPresence, PortableAssetDigest},
        HeadlessScenarioBuilder, RuntimeConfig,
    };

    fn make_save_with_manifest(seed: u64, tick: u64, manifest: AssetManifest) -> PortableSaveFile {
        let mut world = HeadlessScenarioBuilder::new(seed).food("pear", Vec3f::ZERO, 0.25).build().unwrap();
        for _ in 0..tick {
            world.advance_tick();
        }
        PortableSaveFile::from_headless_world(
            format!("phase3-new-game-{seed}"),
            &world,
            RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512),
            manifest,
            Vec::new(),
        )
        .unwrap()
    }

    fn make_base_save(seed: u64, tick: u64, static_entry: AssetManifestEntry) -> PortableSaveFile {
        make_save_with_manifest(seed, tick, AssetManifest { entries: vec![static_entry], ..AssetManifest::empty() })
    }

    fn write_static_asset(root: &Path, name: &str, body: &[u8]) -> AssetManifestEntry {
        let rel = format!("assets/{name}");
        let full = root.join(&rel);
        fs::create_dir_all(full.parent().unwrap()).unwrap();
        fs::write(full, body).unwrap();
        AssetManifestEntry {
            asset_id: format!("static.{name}"),
            kind: AssetKind::Other,
            relative_path: rel,
            digest: PortableAssetDigest::for_bytes(body),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(body.len() as u64),
            provenance: Some("static-fixture".into()),
        }
    }

    fn write_writer_asset(store: &GpuCheckpointAssetStore, kind: &'static str, tag: u64) -> AssetManifestEntry {
        let (_, entry) = store.write_json(kind, &serde_json::json!({ "kind": kind, "tag": tag })).unwrap();
        entry
    }

    fn setup_owned_fixture(
        root: &Path,
        name: &str,
        seed: u64,
    ) -> (PathBuf, PathBuf, AssetManifestEntry, GpuDurableSaveManifest, GpuLoadedSaveManifest) {
        let shared = root.join("shared-source");
        fs::create_dir_all(&shared).unwrap();
        let static_entry = write_static_asset(&shared, "fixture.bin", b"static-payload");
        let save_path = root.join(name);
        let owned = initialize_owned_world_asset_root(
            &save_path,
            &shared,
            &AssetManifest { entries: vec![static_entry.clone()], ..AssetManifest::empty() },
        )
        .unwrap();
        fs::remove_dir_all(shared).unwrap();
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a1 = write_writer_asset(&store, "lifetime-weights", 1);
        let mut save1 = make_base_save(seed, 1, static_entry.clone());
        save1.assets.entries.push(a1);
        drop(store);
        let (mut durable, head) = GpuDurableSaveManifest::publish_snapshot_loaded(&save_path, &owned, &save1).unwrap();
        let claimed = durable.try_claim_owned_reclamation();
        if cfg!(windows) {
            assert!(claimed, "Windows local fixed NTFS owned store should claim reclamation");
        } else {
            assert!(!claimed, "non-Windows platforms must remain non-destructive");
        }
        (save_path, owned, static_entry, durable, head)
    }

    #[cfg(windows)]
    fn advance_gen(
        durable: &GpuDurableSaveManifest,
        head: GpuLoadedSaveManifest,
        seed: u64,
        tick: u64,
        static_entry: &AssetManifestEntry,
        extra_entries: Vec<AssetManifestEntry>,
    ) -> GpuLoadedSaveManifest {
        let expected = head.digest.clone();
        drop(head);
        let mut save = make_base_save(seed, tick, static_entry.clone());
        save.assets.entries.extend(extra_entries);
        let (_, next) = durable.compare_and_swap_loaded(&expected, &save).unwrap();
        next
    }

    #[cfg(windows)]
    fn count_save_generations(dir: &Path, save_name: &str) -> usize {
        let prefix = format!(".{save_name}.save-g");
        fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)))
            .count()
    }

    #[cfg(windows)]
    fn count_gpu_brain_files(owned: &Path) -> usize {
        let dir = owned.join("gpu-brain");
        if !dir.exists() {
            return 0;
        }
        fs::read_dir(dir).unwrap().filter_map(Result::ok).count()
    }

    #[test]
    fn owned_store_path_requires_lowercase_json_and_resolves_only_initialized_stores() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let save = scratch.path().join("island.json");
        assert_eq!(owned_world_asset_root(&save).unwrap(), scratch.path().join(".island.assets"));
        assert!(owned_world_asset_root(&scratch.path().join("island.bak")).is_err());
        assert!(owned_world_asset_root(&scratch.path().join("island.JSON")).is_err());
        assert!(owned_world_asset_root(&scratch.path().join(".hidden.json")).is_err());

        // M5: an empty stray `.island.assets` directory must not divert a save that uses shared assets.
        let fallback = scratch.path().join("legacy-shared");
        fs::create_dir_all(&fallback).unwrap();
        let stray = scratch.path().join(".island.assets");
        fs::create_dir(&stray).unwrap();
        assert_eq!(resolve_save_asset_root(&save, &fallback), fallback);

        // Once initialized with locks (or gpu-brain), resolve_save_asset_root selects it.
        create_zero_byte_lock_file(&stray.join(ASSET_OWNER_LOCK)).unwrap();
        create_zero_byte_lock_file(&stray.join(ASSET_LEASE_LOCK)).unwrap();
        assert_eq!(resolve_save_asset_root(&save, &fallback), stray);
    }

    #[test]
    fn b6_corrupt_lease_lock_errors_and_durable_clone_drops_reclamation_owner() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (_, owned, _, durable, _head) = setup_owned_fixture(scratch.path(), "b6.json", 61);
        let cloned = durable.clone();
        assert!(!cloned.is_owned_reclamation_active(), "Clone must never inherit OwnedReclaimOwner");

        // Non-zero lease lock must return Err instead of silently downgrading to AssetLease::none().
        let corrupt_root = scratch.path().join("corrupt-lease");
        fs::create_dir(&corrupt_root).unwrap();
        fs::write(corrupt_root.join(ASSET_LEASE_LOCK), b"corrupt").unwrap();
        assert!(AssetLease::acquire_shared(&corrupt_root).is_err());
        assert!(AssetLease::try_acquire_shared(&corrupt_root).is_err());
        assert!(GpuCheckpointAssetStore::new(corrupt_root).is_err());
        let _ = owned;
    }

    #[test]
    fn b5_materialize_owned_copy_refuses_legacy_shadow_and_rolls_back_on_drop() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (_, owned, static_entry, _, head) = setup_owned_fixture(scratch.path(), "src.json", 51);
        let existing_legacy = scratch.path().join("legacy.json");
        fs::write(&existing_legacy, b"{}").unwrap();
        assert!(materialize_owned_copy_assets(&existing_legacy, &owned, &[&head.save.assets]).is_err());
        assert!(!owned_world_asset_root(&existing_legacy).unwrap().exists());

        // Creating a copy and dropping without disarm rolls back the new `.assets` directory.
        let aborted = scratch.path().join("aborted-copy.json");
        let aborted_root = owned_world_asset_root(&aborted).unwrap();
        {
            let copy = materialize_owned_copy_assets(&aborted, &owned, &[&head.save.assets]).unwrap();
            assert!(copy.asset_root().is_dir());
            assert!(aborted_root.join(ASSET_LEDGER_FILE).is_file());
        }
        assert!(!aborted_root.exists(), "undisarmed MaterializedOwnedCopy must roll back on drop");

        // Disarmed copy stays intact and validates independently.
        let kept = scratch.path().join("kept-copy.json");
        let mut copy = materialize_owned_copy_assets(&kept, &owned, &[&head.save.assets]).unwrap();
        let copy_root = copy.asset_root().to_path_buf();
        GpuDurableSaveManifest::publish_snapshot(&kept, &copy_root, &head.save).unwrap();
        copy.disarm();
        drop(copy);
        let (_, reopened) = GpuDurableSaveManifest::open_loaded(kept, copy_root).unwrap();
        assert_eq!(reopened.save, head.save);
        let _ = static_entry;
    }

    #[cfg(windows)]
    #[test]
    fn bounded_retention_preserves_two_generations_warm_proof_and_relocatability() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (save_path, owned, static_entry, durable, mut head) =
            setup_owned_fixture(scratch.path(), "world.json", 101);
        for step in 2..=6u64 {
            let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
            let entry = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            head = advance_gen(&durable, head, 101, step, &static_entry, vec![entry]);
        }
        assert_eq!(count_save_generations(scratch.path(), "world.json"), 2);
        assert_eq!(count_gpu_brain_files(&owned), 2);
        assert!(owned.join(&static_entry.relative_path).is_file());

        // Warm proof revalidates cleanly on the current generation.
        let (_, _, proof) = GpuDurableSaveManifest::open_verified_with_proof(&save_path, &owned).unwrap();
        let proof = proof.expect("expected warm manifest proof");
        assert!(proof.revalidate(&save_path, &owned));

        // Relocate the entire bundle to a new directory and verify continued reclamation.
        drop((head, durable));
        let moved = scratch.path().join("relocated");
        fs::create_dir(&moved).unwrap();
        for entry in fs::read_dir(scratch.path()).unwrap().filter_map(Result::ok) {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s == "world.json" || s.starts_with(".world.json.") || s == ".world.assets" {
                fs::rename(entry.path(), moved.join(name)).unwrap();
            }
        }
        let moved_save = moved.join("world.json");
        let moved_owned = moved.join(".world.assets");
        let (mut moved_durable, mut moved_head) =
            GpuDurableSaveManifest::open_loaded(moved_save, &moved_owned).unwrap();
        assert!(moved_durable.try_claim_owned_reclamation());
        let store = GpuCheckpointAssetStore::new(moved_owned.clone()).unwrap();
        let e7 = write_writer_asset(&store, "lifetime-weights", 7);
        drop(store);
        moved_head = advance_gen(&moved_durable, moved_head, 101, 7, &static_entry, vec![e7]);
        assert_eq!(count_save_generations(&moved, "world.json"), 2);
        assert_eq!(count_gpu_brain_files(&moved_owned), 2);
        drop(moved_head);
    }

    #[cfg(windows)]
    #[test]
    fn b1_genesis_phase3_staging_save_assets_are_pinned_forever() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let shared = scratch.path().join("shared");
        fs::create_dir_all(&shared).unwrap();
        let static_entry = write_static_asset(&shared, "fixture.bin", b"static");
        let final_save = scratch.path().join("phase3-new-game-77.json");
        let staging_save = scratch.path().join(".phase3-new-game-77.json.phase3-staging");
        let owned = initialize_owned_world_asset_root(
            &final_save,
            &shared,
            &AssetManifest { entries: vec![static_entry.clone()], ..AssetManifest::empty() },
        )
        .unwrap();
        fs::remove_dir_all(shared).unwrap();

        // Publish gen 1 and gen 2 under staging path (matching admit_staged_new_game).
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let genesis_asset = write_writer_asset(&store, "phenotype", 2);
        drop(store);
        let save1 = make_base_save(77, 0, static_entry.clone());
        let (_, _) = GpuDurableSaveManifest::publish_snapshot_loaded(&staging_save, &owned, &save1).unwrap();
        let mut save2 = make_base_save(77, 0, static_entry.clone());
        save2.assets.entries.push(genesis_asset.clone());
        let (_, _) = GpuDurableSaveManifest::publish_snapshot_loaded(&staging_save, &owned, &save2).unwrap();
        fs::rename(staging_save, &final_save).unwrap();

        let (mut durable, mut head) = GpuDurableSaveManifest::open_loaded(final_save, &owned).unwrap();
        assert!(durable.try_claim_owned_reclamation());

        // Gen 3 still shares `genesis_asset`; gen 4 and gen 5 drop it.
        head = advance_gen(&durable, head, 77, 1, &static_entry, vec![genesis_asset.clone()]);
        for step in 4..=5u64 {
            let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
            let fresh = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            head = advance_gen(&durable, head, 77, step, &static_entry, vec![fresh]);
        }
        drop(head);

        // Gen 3 was retired, but `genesis_asset` and both genesis saves MUST remain valid on disk!
        assert!(owned.join(&genesis_asset.relative_path).is_file(), "B1: genesis asset was deleted!");
        assert_eq!(count_save_generations(scratch.path(), "phase3-new-game-77.json"), 2);
        let genesis_saves: Vec<PathBuf> = fs::read_dir(scratch.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("..phase3-new-game-77.json.phase3-staging.save-g"))
            })
            .collect();
        assert_eq!(genesis_saves.len(), 2, "B1: both genesis staging saves must stay intact");
        for p in genesis_saves {
            PortableSaveFile::from_json_file(p).unwrap().validate_with_asset_root(&owned).unwrap();
        }
    }

    #[cfg(windows)]
    #[test]
    fn b2_non_canonical_asset_path_spelling_is_protected_by_file_id() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (_, owned, static_entry, durable, mut head) = setup_owned_fixture(scratch.path(), "b2.json", 202);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let canonical_entry = write_writer_asset(&store, "phenotype", 10);
        let e3 = write_writer_asset(&store, "lifetime-weights", 30);
        drop(store);

        // Gen 2 uses canonical `gpu-brain/phenotype-...json`.
        head = advance_gen(&durable, head, 202, 2, &static_entry, vec![canonical_entry.clone()]);

        // Gen 3 uses double-slash (`gpu-brain//...`) and Gen 4 uses Windows uppercase
        // backslash (`GPU-BRAIN\\...`), both resolving to the exact same FileId.
        let mut slash_aliased = canonical_entry.clone();
        slash_aliased.relative_path = canonical_entry.relative_path.replace('/', "//");
        let mut case_aliased = canonical_entry.clone();
        case_aliased.relative_path = canonical_entry.relative_path.replace('/', "\\").to_ascii_uppercase();
        head = advance_gen(&durable, head, 202, 3, &static_entry, vec![slash_aliased, e3.clone()]);
        head = advance_gen(&durable, head, 202, 4, &static_entry, vec![case_aliased, e3]);
        drop(head);

        assert!(
            owned.join(&canonical_entry.relative_path).is_file(),
            "B2: live asset referenced via non-canonical path was deleted!"
        );
    }

    #[cfg(windows)]
    #[test]
    fn b3_same_stem_unverified_sibling_and_unknown_subdir_fail_closed_while_isolated_sibling_allows_reclaim() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (_, owned, static_entry, durable, mut head) = setup_owned_fixture(scratch.path(), "island.json", 303);

        // 1) Same-stem `.bak` blocks reclamation.
        let bak = scratch.path().join("island.bak");
        fs::write(&bak, b"backup").unwrap();
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let e2 = write_writer_asset(&store, "lifetime-weights", 2);
        let e3 = write_writer_asset(&store, "lifetime-weights", 3);
        drop(store);
        head = advance_gen(&durable, head, 303, 2, &static_entry, vec![e2]);
        head = advance_gen(&durable, head, 303, 3, &static_entry, vec![e3]);
        assert_eq!(count_save_generations(scratch.path(), "island.json"), 3, "B3: .bak must block reclaim");
        fs::remove_file(bak).unwrap();

        // 2) Unknown subdirectory `backups/` blocks reclamation.
        let backups = scratch.path().join("backups");
        fs::create_dir(&backups).unwrap();
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let e4 = write_writer_asset(&store, "lifetime-weights", 4);
        drop(store);
        head = advance_gen(&durable, head, 303, 4, &static_entry, vec![e4]);
        assert_eq!(count_save_generations(scratch.path(), "island.json"), 4, "B3: unknown subdir must block reclaim");
        fs::remove_dir(backups).unwrap();

        // 3) Unisolated sibling JSON without its own `.assets` blocks reclamation.
        let legacy_sib = scratch.path().join("legacy-sib.json");
        make_base_save(309, 1, static_entry.clone()).to_json_file(&legacy_sib).unwrap();
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let e5 = write_writer_asset(&store, "lifetime-weights", 5);
        drop(store);
        head = advance_gen(&durable, head, 303, 5, &static_entry, vec![e5]);
        assert_eq!(count_save_generations(scratch.path(), "island.json"), 5, "B3: legacy sibling must block reclaim");
        fs::remove_file(legacy_sib).unwrap();

        // 4) Foreign filename in the same directory is refused up front (R2) without
        // writing to disk or tainting `owned`; subsequent commits continue cleanly.
        let shared_sib = scratch.path().join("world-b.json");
        let sib_save = make_base_save(304, 1, static_entry.clone());
        assert!(
            GpuDurableSaveManifest::publish_snapshot(&shared_sib, &owned, &sib_save).is_err(),
            "R2: foreign filename must be refused against owned store"
        );
        assert!(!shared_sib.exists());
        assert!(!read_ledger_direct(&owned).unwrap().unwrap().tainted);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let e6 = write_writer_asset(&store, "lifetime-weights", 6);
        drop(store);
        head = advance_gen(&durable, head, 303, 6, &static_entry, vec![e6]);
        assert_eq!(count_save_generations(scratch.path(), "island.json"), 4);
        drop(head);

        let scratch2 = alife_storage::TemporaryDirectory::new().unwrap();
        let (_, owned2, static2, durable2, mut head2) = setup_owned_fixture(scratch2.path(), "alpha.json", 401);
        // Create a genuinely independent sibling `beta.json` with its own `.beta.assets` and ledger.
        let beta_path = scratch2.path().join("beta.json");
        let mut beta_copy = materialize_owned_copy_assets(&beta_path, &owned2, &[&head2.save.assets]).unwrap();
        let beta_owned = beta_copy.asset_root().to_path_buf();
        GpuDurableSaveManifest::publish_snapshot(&beta_path, &beta_owned, &head2.save).unwrap();
        beta_copy.disarm();
        drop(beta_copy);

        // Also place a valid UX settings JSON + lock beside `alpha.json`.
        fs::write(
            scratch2.path().join("ux.json"),
            serde_json::json!({"schema": FVR05_PRODUCTION_UX_SCHEMA, "schema_version": 1}).to_string(),
        )
        .unwrap();
        create_zero_byte_lock_file(&scratch2.path().join("ux.json.lock")).unwrap();

        for step in 2..=4u64 {
            let store = GpuCheckpointAssetStore::new(owned2.clone()).unwrap();
            let e = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            head2 = advance_gen(&durable2, head2, 401, step, &static2, vec![e]);
        }
        drop(head2);
        assert_eq!(count_save_generations(scratch2.path(), "alpha.json"), 2);
        assert_eq!(count_gpu_brain_files(&owned2), 2);
        let (_, beta_reopened) = GpuDurableSaveManifest::open_loaded(beta_path, beta_owned).unwrap();
        assert_eq!(beta_reopened.save.deterministic_seed, 401);
    }

    #[cfg(windows)]
    #[test]
    fn m1_unrecorded_file_preserved_and_m2_step1_crash_resumes_step2_on_next_save() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (_, owned, static_entry, durable, mut head) = setup_owned_fixture(scratch.path(), "m12.json", 501);

        // Hold an extra reader lease during gen 2 & gen 3 so gen 1 is NOT yet retired.
        let reader_lease = AssetLease::acquire_shared(&owned).unwrap();
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a2 = write_writer_asset(&store, "lifetime-weights", 2);
        let a3 = write_writer_asset(&store, "lifetime-weights", 3);
        drop(store);
        let gen1_asset_rel = head
            .save
            .assets
            .entries
            .iter()
            .find(|e| e.relative_path.starts_with("gpu-brain/"))
            .unwrap()
            .relative_path
            .clone();
        head = advance_gen(&durable, head, 501, 2, &static_entry, vec![a2]);
        head = advance_gen(&durable, head, 501, 3, &static_entry, vec![a3]);
        assert_eq!(count_save_generations(scratch.path(), "m12.json"), 3);

        // Simulate a crash right after Step 1 unlinked gen 1's `.save-g` file
        // while gen 1's ledger entry and `gpu-brain/` asset are still present.
        let gen1_save_name = read_ledger_direct(&owned).unwrap().unwrap().generations[0].save_file_name.clone();
        fs::remove_file(scratch.path().join(gen1_save_name)).unwrap();
        assert!(owned.join(&gen1_asset_rel).is_file());

        // Also drop an unrecorded spoofed `gpu-brain/` file not in the ledger (M1),
        // and tamper with gen 2's recorded `gpu-brain/` file bytes so BLAKE3 mismatches.
        let unrecorded_rel = "gpu-brain/lifetime-weights-deadbeefcafebabe.json";
        fs::write(owned.join(unrecorded_rel), b"{}").unwrap();
        let gen2_asset_rel =
            read_ledger_direct(&owned).unwrap().unwrap().generations[1].writer_assets[0].relative_path.clone();
        let mut tampered_bytes = fs::read(owned.join(&gen2_asset_rel)).unwrap();
        tampered_bytes[0] ^= 0x20;
        fs::write(owned.join(&gen2_asset_rel), tampered_bytes).unwrap();

        // Release reader lease and advance to gen 4: Step 2 MUST clean gen 1's orphaned asset
        // while preserving both the unrecorded M1 file and the BLAKE3-mismatched file!
        drop(reader_lease);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a4 = write_writer_asset(&store, "lifetime-weights", 4);
        drop(store);
        head = advance_gen(&durable, head, 501, 4, &static_entry, vec![a4]);
        drop(head);

        assert!(!owned.join(gen1_asset_rel).is_file(), "M2: orphaned Step-2 asset must be cleaned on next commit");
        assert!(owned.join(unrecorded_rel).is_file(), "M1: unrecorded gpu-brain file must never be deleted");
        assert!(owned.join(gen2_asset_rel).is_file(), "M1: BLAKE3-mismatched file must never be deleted");
    }

    #[cfg(windows)]
    #[test]
    fn active_reader_and_journal_generations_keep_prior_assets_safe() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (save_path, owned, static_entry, durable, head) = setup_owned_fixture(scratch.path(), "journal.json", 601);

        // Publish a journal-only generation on gen 1 (advancing pointer generation to 2
        // while backing save remains gen 1!).
        let empty_journal = GpuSleepTransactionJournalV2::empty(&head).unwrap();
        durable.publish_sleep_transaction_journal(&head, &empty_journal).unwrap();
        drop(head);
        let head = durable.load().unwrap();
        assert_eq!(head.authority_generation(), Some(2));

        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a3 = write_writer_asset(&store, "lifetime-weights", 3);
        drop(store);
        // Gen 3 exact save replaces pointer gen 2 (whose backing save is gen 1):
        // gen 1 MUST be kept as `prev_save_gen`!
        let head = advance_gen(&durable, head, 601, 3, &static_entry, vec![a3]);
        assert_eq!(count_save_generations(scratch.path(), "journal.json"), 2);

        // An open reader on gen 3 pauses reclamation on gen 4 & gen 5.
        let (_r_durable, r_loaded) = GpuDurableSaveManifest::open_loaded(save_path, &owned).unwrap();
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a4 = write_writer_asset(&store, "lifetime-weights", 4);
        let a5 = write_writer_asset(&store, "lifetime-weights", 5);
        drop(store);
        let head = advance_gen(&durable, head, 601, 4, &static_entry, vec![a4]);
        let head = advance_gen(&durable, head, 601, 5, &static_entry, vec![a5]);
        assert_eq!(count_save_generations(scratch.path(), "journal.json"), 4);

        // Dropping the reader allows retirement (capped at 2 per commit, M4).
        drop(r_loaded);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a6 = write_writer_asset(&store, "lifetime-weights", 6);
        drop(store);
        let head = advance_gen(&durable, head, 601, 6, &static_entry, vec![a6]);
        // Started with 4 + 1 = 5 saves; max 2 retired per commit -> 3 left (gen 4 deferred & kept valid!).
        assert_eq!(count_save_generations(scratch.path(), "journal.json"), 3);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a7 = write_writer_asset(&store, "lifetime-weights", 7);
        drop(store);
        let _head = advance_gen(&durable, head, 601, 7, &static_entry, vec![a7]);
        assert_eq!(count_save_generations(scratch.path(), "journal.json"), 2);
    }

    #[cfg(windows)]
    fn production_fixture_root_and_tiny_manifest() -> (PathBuf, AssetManifest) {
        let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let manifest = AssetManifest::from_json_file(fixture_root.join("tiny_asset_manifest.json")).unwrap();
        assert!(
            manifest
                .entries
                .iter()
                .any(|e| e.presence == AssetPresence::Optional && !fixture_root.join(&e.relative_path).exists()),
            "expected genuine tiny_asset_manifest.json to include an absent Optional entry"
        );
        (fixture_root, manifest)
    }

    #[cfg(windows)]
    #[test]
    fn r1_genuine_tiny_manifest_bounds_six_saves_with_genesis_launcher_siblings_and_copy() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (fixture_root, tiny_manifest) = production_fixture_root_and_tiny_manifest();
        let seed = 73_129u64;
        let save_name = format!("phase3-new-game-{seed}.json");
        let final_save = scratch.path().join(&save_name);
        let staging_save = scratch.path().join(format!(".{save_name}.phase3-staging"));
        let owned = initialize_owned_world_asset_root(&final_save, &fixture_root, &tiny_manifest).unwrap();

        // Publish genesis staging gen 1 and gen 2 (matching admit_staged_new_game).
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let genesis_asset = write_writer_asset(&store, "phenotype", 2);
        let retained_shared = write_writer_asset(&store, "phenotype", 999);
        drop(store);
        let save1 = make_save_with_manifest(seed, 0, tiny_manifest.clone());
        GpuDurableSaveManifest::publish_snapshot(&staging_save, &owned, &save1).unwrap();
        let mut save2 = make_save_with_manifest(seed, 0, tiny_manifest.clone());
        save2.assets.entries.push(genesis_asset.clone());
        GpuDurableSaveManifest::publish_snapshot(&staging_save, &owned, &save2).unwrap();
        fs::rename(staging_save, &final_save).unwrap();

        let (mut durable, mut head) = GpuDurableSaveManifest::open_loaded(final_save, &owned).unwrap();
        assert!(durable.try_claim_owned_reclamation());

        // Populate ordinary launcher sibling artifacts in `save_parent` (`target/artifacts/fvr05`).
        fs::create_dir(scratch.path().join("world-slots")).unwrap();
        fs::create_dir(scratch.path().join("config")).unwrap();
        fs::create_dir(scratch.path().join(format!(".phase3-new-game-{seed}.lineage"))).unwrap();

        let ux_path = scratch.path().join("MinSpecComfort1080p_production_ux_settings.json");
        fs::write(ux_path, serde_json::json!({"schema": FVR05_PRODUCTION_UX_SCHEMA, "schema_version": 1}).to_string())
            .unwrap();
        create_zero_byte_lock_file(&scratch.path().join("MinSpecComfort1080p_production_ux_settings.json.lock"))
            .unwrap();
        let bad_ux_bytes = b"corrupt-ux-json";
        let bad_ux_hash = Blake3Digest::for_bytes(bad_ux_bytes);
        fs::write(
            scratch.path().join(format!("MinSpecComfort1080p_production_ux_settings.json.invalid-{bad_ux_hash}")),
            bad_ux_bytes,
        )
        .unwrap();

        fs::write(
            scratch.path().join(format!("phase3-new-game-{seed}.headless.json")),
            serde_json::json!({"mode": "headless-max", "checkpoint_verified": true}).to_string(),
        )
        .unwrap();
        fs::write(scratch.path().join(format!("phase3-new-game-{seed}.stop")), b"stop\r\n").unwrap();

        // Independent sibling launcher world with its own `.assets`, `.headless.json`, and `.stop`.
        let sib_save_path = scratch.path().join("phase3-new-game-88888.json");
        let sib_owned = initialize_owned_world_asset_root(&sib_save_path, &fixture_root, &tiny_manifest).unwrap();
        let sib_save = make_save_with_manifest(88_888, 1, tiny_manifest.clone());
        GpuDurableSaveManifest::publish_snapshot(&sib_save_path, &sib_owned, &sib_save).unwrap();
        fs::write(
            scratch.path().join("phase3-new-game-88888.headless.json"),
            serde_json::json!({"mode": "headless-max", "checkpoint_verified": true}).to_string(),
        )
        .unwrap();
        fs::write(scratch.path().join("phase3-new-game-88888.stop"), b"stop\n").unwrap();

        // Manual Save-As copy created via complete_manual_save (`MinSpecComfort1080p_created_world_save.json`).
        let copy_path = scratch.path().join("MinSpecComfort1080p_created_world_save.json");
        durable.complete_manual_save(&copy_path, &head).unwrap();

        // Advance 7 consecutive saves (gens 3..=9) using genuine `tiny_asset_manifest.json`.
        for step in 3..=9u64 {
            let expected = head.digest.clone();
            drop(head);
            let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
            let fresh = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            let mut next_save = make_save_with_manifest(seed, step, tiny_manifest.clone());
            if step == 3 {
                next_save.assets.entries.push(genesis_asset.clone());
            }
            next_save.assets.entries.push(retained_shared.clone());
            next_save.assets.entries.push(fresh);
            head = durable.compare_and_swap_loaded(&expected, &next_save).unwrap().1;
        }

        // Steady-state bounds: exactly 2 live `.save-g*` files, genesis + retained deps intact,
        // and only 4 `gpu-brain/` files (`genesis_asset`, `retained_shared`, gen 8, gen 9).
        assert_eq!(count_save_generations(scratch.path(), &save_name), 2);
        assert!(owned.join(&genesis_asset.relative_path).is_file(), "genesis asset must stay pinned");
        assert!(owned.join(&retained_shared.relative_path).is_file(), "retained shared asset must stay pinned");
        assert_eq!(count_gpu_brain_files(&owned), 4);

        let genesis_saves: Vec<PathBuf> = fs::read_dir(scratch.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&format!("..{save_name}.phase3-staging.save-g")))
            })
            .collect();
        assert_eq!(genesis_saves.len(), 2);
        for p in genesis_saves {
            PortableSaveFile::from_json_file(p).unwrap().validate_with_asset_root(&owned).unwrap();
        }

        // Interrupted-save temp file blocks retirement fail-closed; removing it resumes bounds.
        let interrupted_tmp = scratch.path().join(format!(".{save_name}.gpu-cas-999-1.tmp"));
        fs::write(&interrupted_tmp, b"partial-save").unwrap();
        let expected = head.digest.clone();
        drop(head);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let e10 = write_writer_asset(&store, "lifetime-weights", 10);
        drop(store);
        let mut save10 = make_save_with_manifest(seed, 10, tiny_manifest.clone());
        save10.assets.entries.push(retained_shared.clone());
        save10.assets.entries.push(e10);
        head = durable.compare_and_swap_loaded(&expected, &save10).unwrap().1;
        assert_eq!(count_save_generations(scratch.path(), &save_name), 3, "interrupted save tmp must block reclaim");

        fs::remove_file(interrupted_tmp).unwrap();
        let expected = head.digest.clone();
        drop(head);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let e11 = write_writer_asset(&store, "lifetime-weights", 11);
        drop(store);
        let mut save11 = make_save_with_manifest(seed, 11, tiny_manifest);
        save11.assets.entries.push(retained_shared);
        save11.assets.entries.push(e11);
        let _head = durable.compare_and_swap_loaded(&expected, &save11).unwrap().1;
        assert_eq!(count_save_generations(scratch.path(), &save_name), 2);
        assert_eq!(count_gpu_brain_files(&owned), 4);

        // Both the manual Save-As copy and the sibling world still validate independently.
        let copy_owned = owned_world_asset_root(&copy_path).unwrap();
        let (_, reopened_copy) = GpuDurableSaveManifest::open_loaded(copy_path, copy_owned).unwrap();
        assert_eq!(reopened_copy.save.deterministic_seed, seed);
        let (_, reopened_sib) = GpuDurableSaveManifest::open_loaded(sib_save_path, sib_owned).unwrap();
        assert_eq!(reopened_sib.save.deterministic_seed, 88_888);
    }

    #[cfg(windows)]
    #[test]
    fn r2_cross_directory_and_foreign_path_publish_refused_and_same_path_taints() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let dir_a = scratch.path().join("dir-a");
        let dir_b = scratch.path().join("dir-b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        let (save_a, owned_a, static_entry, durable_a, mut head_a) = setup_owned_fixture(&dir_a, "world.json", 211);

        // 1) Cross-directory publish with the SAME basename is refused cleanly.
        let dir_b_same = dir_b.join("world.json");
        assert!(GpuDurableSaveManifest::publish_snapshot(&dir_b_same, &owned_a, &head_a.save).is_err());
        assert!(!dir_b_same.exists());
        assert!(!read_ledger_direct(&owned_a).unwrap().unwrap().tainted);

        // 2) Cross-directory publish with a DIFFERENT basename is refused cleanly.
        let dir_b_copy = dir_b.join("copy.json");
        assert!(GpuDurableSaveManifest::publish_snapshot(&dir_b_copy, &owned_a, &head_a.save).is_err());
        assert!(!dir_b_copy.exists());

        // 3) Same-directory publish with a DIFFERENT basename is refused cleanly.
        let dir_a_other = dir_a.join("other.json");
        assert!(GpuDurableSaveManifest::publish_snapshot(&dir_a_other, &owned_a, &head_a.save).is_err());
        assert!(!dir_a_other.exists());

        // 4) Same-path overwrite with a DIFFERENT world identity succeeds and permanently taints the ledger.
        drop(head_a);
        let foreign_world = make_base_save(212, 2, static_entry.clone());
        head_a = GpuDurableSaveManifest::publish_snapshot(&save_a, &owned_a, &foreign_world).unwrap();
        assert!(read_ledger_direct(&owned_a).unwrap().unwrap().tainted, "different world on same path must taint");

        let (mut reopened, _) = GpuDurableSaveManifest::open_loaded(save_a, &owned_a).unwrap();
        assert!(!reopened.try_claim_owned_reclamation(), "tainted store must refuse reclamation claim");
        drop(reopened);

        // Existing claimed durable handle must also retire 0 generations once ledger is tainted.
        for step in 3..=4u64 {
            let store = GpuCheckpointAssetStore::new(owned_a.clone()).unwrap();
            let e = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            head_a = advance_gen(&durable_a, head_a, 212, step, &static_entry, vec![e]);
        }
        drop(head_a);
        assert_eq!(count_save_generations(&dir_a, "world.json"), 4, "tainted ledger must never delete");
    }

    #[cfg(windows)]
    #[test]
    fn r3_junction_ancestor_allows_create_resolve_open_save_while_disabling_retirement() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (fixture_root, tiny_manifest) = production_fixture_root_and_tiny_manifest();
        let real_dir = scratch.path().join("real");
        let junction_dir = scratch.path().join("junction");
        let empty_fallback = scratch.path().join("empty-fallback");
        fs::create_dir_all(&real_dir).unwrap();
        fs::create_dir_all(&empty_fallback).unwrap();

        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction_dir)
            .arg(&real_dir)
            .output()
            .unwrap();
        assert!(status.status.success(), "mklink /J failed: {}", String::from_utf8_lossy(&status.stderr));
        struct JunctionCleanup(PathBuf);
        impl Drop for JunctionCleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir(&self.0);
            }
        }
        let junction_guard = JunctionCleanup(junction_dir.clone());

        // Init, resolve, publish, open, copy, and save ALL succeed through the junction ancestor.
        let j_save = junction_dir.join("world.json");
        let j_owned = initialize_owned_world_asset_root(&j_save, &fixture_root, &tiny_manifest).unwrap();
        assert_eq!(resolve_save_asset_root(&j_save, &empty_fallback), j_owned);

        let store = GpuCheckpointAssetStore::new(j_owned.clone()).unwrap();
        let a1 = write_writer_asset(&store, "lifetime-weights", 1);
        drop(store);
        let mut save1 = make_save_with_manifest(313, 1, tiny_manifest.clone());
        save1.assets.entries.push(a1);
        let (mut j_durable, mut j_head) =
            GpuDurableSaveManifest::publish_snapshot_loaded(&j_save, &j_owned, &save1).unwrap();
        assert!(!j_durable.try_claim_owned_reclamation(), "R3: junction ancestor must disable reclamation");

        let (mut j_reopened, _) = GpuDurableSaveManifest::open_loaded(j_save, &j_owned).unwrap();
        assert!(!j_reopened.try_claim_owned_reclamation(), "R3: open_loaded via junction must disable reclamation");
        drop(j_reopened);

        // Copying through the junction ancestor also succeeds (and rolls back on drop).
        let j_copy = junction_dir.join("copy.json");
        let j_copy_assets = owned_world_asset_root(&j_copy).unwrap();
        {
            let copy = materialize_owned_copy_assets(&j_copy, &j_owned, &[&j_head.save.assets]).unwrap();
            assert!(copy.asset_root().is_dir());
        }
        assert!(!j_copy_assets.exists());

        for step in 2..=4u64 {
            let expected = j_head.digest.clone();
            drop(j_head);
            let store = GpuCheckpointAssetStore::new(j_owned.clone()).unwrap();
            let e = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            let mut save = make_save_with_manifest(313, step, tiny_manifest.clone());
            save.assets.entries.push(e);
            j_head = j_durable.compare_and_swap_loaded(&expected, &save).unwrap().1;
        }
        assert_eq!(count_save_generations(&real_dir, "world.json"), 4, "R3: 0 deletions through junction");
        drop((j_head, j_durable, junction_guard));

        // Opening the exact same world directly (no junction) enables bounded retirement cleanly.
        let real_save = real_dir.join("world.json");
        let real_owned = real_dir.join(".world.assets");
        let (mut direct_durable, mut direct_head) =
            GpuDurableSaveManifest::open_loaded(real_save, &real_owned).unwrap();
        assert!(direct_durable.try_claim_owned_reclamation());
        for step in 5..=6u64 {
            let expected = direct_head.digest.clone();
            drop(direct_head);
            let store = GpuCheckpointAssetStore::new(real_owned.clone()).unwrap();
            let e = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            let mut save = make_save_with_manifest(313, step, tiny_manifest.clone());
            save.assets.entries.push(e);
            direct_head = direct_durable.compare_and_swap_loaded(&expected, &save).unwrap().1;
        }
        drop(direct_head);
        assert_eq!(count_save_generations(&real_dir, "world.json"), 2);
        assert_eq!(count_gpu_brain_files(&real_owned), 2);
    }

    #[test]
    fn r4_materialize_owned_copy_requires_required_assets_and_tolerates_missing_optional() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let source_root = scratch.path().join("source");
        fs::create_dir_all(&source_root).unwrap();
        let req_present = write_static_asset(&source_root, "present.bin", b"present-bytes");
        let opt_present_bytes = b"optional-present";
        let mut opt_present = write_static_asset(&source_root, "opt_present.bin", opt_present_bytes);
        opt_present.presence = AssetPresence::Optional;
        let opt_missing = AssetManifestEntry {
            asset_id: "static.opt_missing".into(),
            kind: AssetKind::Other,
            relative_path: "assets/opt_missing.bin".into(),
            digest: PortableAssetDigest::for_bytes(b"unused"),
            presence: AssetPresence::Optional,
            schema_version: 1,
            size_bytes: Some(6),
            provenance: Some("static-fixture".into()),
        };
        let req_missing = AssetManifestEntry {
            asset_id: "static.req_missing".into(),
            kind: AssetKind::Other,
            relative_path: "assets/req_missing.bin".into(),
            digest: PortableAssetDigest::for_bytes(b"missing"),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(7),
            provenance: Some("static-fixture".into()),
        };

        // Missing Optional + present Optional + present Required succeeds.
        let ok_target = scratch.path().join("ok-copy.json");
        let ok_manifest =
            AssetManifest { entries: vec![req_present.clone(), opt_present, opt_missing], ..AssetManifest::empty() };
        let copy = materialize_owned_copy_assets(&ok_target, &source_root, &[&ok_manifest]).unwrap();
        assert!(copy.asset_root().join("assets/present.bin").is_file());
        assert!(copy.asset_root().join("assets/opt_present.bin").is_file());
        assert!(!copy.asset_root().join("assets/opt_missing.bin").exists());
        drop(copy);

        // Missing Required fails and rolls back the target `.assets` directory.
        let fail_target = scratch.path().join("fail-copy.json");
        let fail_manifest = AssetManifest { entries: vec![req_present, req_missing], ..AssetManifest::empty() };
        assert!(materialize_owned_copy_assets(&fail_target, &source_root, &[&fail_manifest]).is_err());
        assert!(!owned_world_asset_root(&fail_target).unwrap().exists());
    }

    #[cfg(windows)]
    #[test]
    fn r5_live_post_commit_reclaim_handles_precommit_clone_and_blocks_on_older_reader_store_clone_and_owner_lock() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (save_path, owned, static_entry, durable, mut head) = setup_owned_fixture(scratch.path(), "live.json", 505);
        // Live runtime keeps a single GpuCheckpointAssetStore open across commits.
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();

        let live_step = |prior: GpuLoadedSaveManifest, tick: u64| -> (GpuLoadedSaveManifest, GpuLoadedSaveManifest) {
            let fresh = write_writer_asset(&store, "lifetime-weights", tick);
            let mut next = make_base_save(505, tick, static_entry.clone());
            next.assets.entries.push(fresh);
            let (_, published) =
                durable.compare_and_swap_checkpoint_with_restore(&prior.digest, &next, None).unwrap().unwrap();
            (prior, published)
        };

        // Gen 2: only 2 generations exist.
        let (prior_g1, g2) = live_step(head, 2);
        durable.reclaim_owned_after_publish(&store, &prior_g1, &g2);
        drop(prior_g1);
        assert_eq!(count_save_generations(scratch.path(), "live.json"), 2);

        // Gen 3 with a ManualCheckpointPrecommit-style clone of `prior` (gen 2):
        // `reclaim_owned_after_publish` MUST retire gen 1 while keeping gen 2 & gen 3 pinned.
        let (prior_g2, g3) = live_step(g2, 3);
        let precommit_clone = prior_g2.clone();
        durable.reclaim_owned_after_publish(&store, &prior_g2, &g3);
        assert_eq!(count_save_generations(scratch.path(), "live.json"), 2);
        assert_eq!(count_gpu_brain_files(&owned), 2);
        drop(precommit_clone);

        // Gen 4 while an older-generation handle (`prior_g2`, gen 2) is still held:
        // its independent AssetLease MUST block retirement!
        let (prior_g3, g4) = live_step(g3, 4);
        durable.reclaim_owned_after_publish(&store, &prior_g3, &g4);
        assert_eq!(
            count_save_generations(scratch.path(), "live.json"),
            3,
            "older-generation lease must block post-commit reclamation"
        );
        drop(prior_g2);

        // Gen 5 while a cloned store (`store_clone`, e.g., async sleep worker) is held:
        // `require_unique = true` MUST block retirement!
        let store_clone = store.clone();
        let (prior_g4, g5) = live_step(g4, 5);
        durable.reclaim_owned_after_publish(&store, &prior_g4, &g5);
        assert_eq!(
            count_save_generations(scratch.path(), "live.json"),
            4,
            "cloned GpuCheckpointAssetStore must block post-commit reclamation"
        );
        drop((store_clone, prior_g3, prior_g4));

        // Gen 6 & Gen 7 with no extra holders drain back to 2 generations.
        let (prior_g5, g6) = live_step(g5, 6);
        durable.reclaim_owned_after_publish(&store, &prior_g5, &g6);
        assert_eq!(count_save_generations(scratch.path(), "live.json"), 3);
        drop(prior_g5);
        let (prior_g6, g7) = live_step(g6, 7);
        durable.reclaim_owned_after_publish(&store, &prior_g6, &g7);
        assert_eq!(count_save_generations(scratch.path(), "live.json"), 2);
        assert_eq!(count_gpu_brain_files(&owned), 2);
        head = g7;

        // Exclusive owner lock blocks a second session from claiming reclamation.
        let (mut second_durable, _second_head) = GpuDurableSaveManifest::open_loaded(save_path, owned).unwrap();
        assert!(!second_durable.try_claim_owned_reclamation(), "owner lock must block second session");
        drop((prior_g6, head, store, durable));
    }

    #[cfg(windows)]
    #[test]
    fn r6_step1_skipped_save_aborts_step2_and_preserves_shared_gpu_brain_asset() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let shared = scratch.path().join("shared");
        fs::create_dir_all(&shared).unwrap();
        let static_entry = write_static_asset(&shared, "fixture.bin", b"static");
        let save_path = scratch.path().join("r6.json");
        let owned = initialize_owned_world_asset_root(
            &save_path,
            &shared,
            &AssetManifest { entries: vec![static_entry.clone()], ..AssetManifest::empty() },
        )
        .unwrap();
        fs::remove_dir_all(shared).unwrap();

        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let shared_brain = write_writer_asset(&store, "phenotype", 42);
        let a2 = write_writer_asset(&store, "lifetime-weights", 2);
        let a3 = write_writer_asset(&store, "lifetime-weights", 3);
        let a4 = write_writer_asset(&store, "lifetime-weights", 4);
        drop(store);

        // Gen 1 and Gen 2 both reference `shared_brain`. Hold an extra reader lease so
        // gens 1..=3 accumulate, then pin Gen 2's `.save-g*` with an open handle on Gen 4.
        let mut save1 = make_base_save(606, 1, static_entry.clone());
        save1.assets.entries.push(shared_brain.clone());
        let (mut durable, mut head) =
            GpuDurableSaveManifest::publish_snapshot_loaded(save_path, &owned, &save1).unwrap();
        assert!(durable.try_claim_owned_reclamation());

        let reader_lease = AssetLease::acquire_shared(&owned).unwrap();
        head = advance_gen(&durable, head, 606, 2, &static_entry, vec![shared_brain.clone(), a2]);
        head = advance_gen(&durable, head, 606, 3, &static_entry, vec![a3]);
        assert_eq!(count_save_generations(scratch.path(), "r6.json"), 3);

        let ledger = read_ledger_direct(&owned).unwrap().unwrap();
        let g1_path = scratch.path().join(&ledger.generations[0].save_file_name);
        let g2_path = scratch.path().join(&ledger.generations[1].save_file_name);
        let pin_g2 = fs::File::open(&g2_path).unwrap();

        // Release reader lease and advance to Gen 4: Step 1 unlinks g1, gets Skipped on g2,
        // and MUST abort Step 2 so `shared_brain` remains intact for g2!
        drop(reader_lease);
        head = advance_gen(&durable, head, 606, 4, &static_entry, vec![a4]);
        assert!(!g1_path.exists());
        assert!(g2_path.is_file());
        assert!(owned.join(&shared_brain.relative_path).is_file(), "R6: shared asset must survive Step-1 Skipped");
        PortableSaveFile::from_json_file(&g2_path).unwrap().validate_with_asset_root(&owned).unwrap();

        // Releasing the handle on g2 cleans g1's deferred ledger entry, g2, and `shared_brain` on Gen 5
        // (leaving deferred g3 + g4 + g5 = 3), then Gen 6 drains g3 down to 2.
        drop(pin_g2);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a5 = write_writer_asset(&store, "lifetime-weights", 5);
        let a6 = write_writer_asset(&store, "lifetime-weights", 6);
        drop(store);
        let head = advance_gen(&durable, head, 606, 5, &static_entry, vec![a5]);
        assert!(!g2_path.exists());
        assert!(!owned.join(shared_brain.relative_path).is_file());
        assert_eq!(count_save_generations(scratch.path(), "r6.json"), 3);
        let _head = advance_gen(&durable, head, 606, 6, &static_entry, vec![a6]);
        assert_eq!(count_save_generations(scratch.path(), "r6.json"), 2);
    }

    #[cfg(all(windows, feature = "epoch-reader-leases"))]
    #[test]
    fn r1_epoch_readers_with_optional_asset_pins_live_gpu_brain_during_reclaim() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (fixture_root, tiny_manifest) = production_fixture_root_and_tiny_manifest();
        let save_path = scratch.path().join("epoch.json");
        let owned = initialize_owned_world_asset_root(&save_path, &fixture_root, &tiny_manifest).unwrap();
        let canonical_owned = fs::canonicalize(&owned).unwrap();

        // Wait briefly if another parallel unit test holds the process-local Readers slot.
        let readers = (0..100)
            .find_map(|_| {
                if let Some(r) = crate::epoch_readers::Readers::subscribe(canonical_owned.clone()) {
                    Some(r)
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    None
                }
            })
            .expect("subscribe epoch_readers");

        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a1 = write_writer_asset(&store, "lifetime-weights", 1);
        drop(store);
        let mut save1 = make_save_with_manifest(707, 1, tiny_manifest.clone());
        save1.assets.entries.push(a1.clone());
        let (mut durable, mut head) =
            GpuDurableSaveManifest::publish_snapshot_loaded(save_path, &owned, &save1).unwrap();
        assert!(durable.try_claim_owned_reclamation());

        // Hold an epoch_readers lease (NOT an OS AssetLease) on gen 1, including the
        // absent Optional entry from `tiny_asset_manifest.json` plus `a1`.
        let epoch_lease = crate::epoch_readers::Lease::from_save(&canonical_owned, &save1);

        for step in 2..=3u64 {
            let expected = head.digest.clone();
            drop(head);
            let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
            let e = write_writer_asset(&store, "lifetime-weights", step);
            drop(store);
            let mut save = make_save_with_manifest(707, step, tiny_manifest.clone());
            save.assets.entries.push(e);
            head = durable.compare_and_swap_loaded(&expected, &save).unwrap().1;
        }
        // Gen 1's `.save-g*` retired cleanly (absent Optional did NOT abort reclaim!),
        // while `a1` remained pinned by `epoch_readers::Protected`!
        assert_eq!(count_save_generations(scratch.path(), "epoch.json"), 2);
        assert!(owned.join(&a1.relative_path).is_file(), "epoch_readers lease must pin live gpu-brain asset");

        // Dropping the epoch lease lets Gen 4 retire `a1` cleanly.
        drop(epoch_lease);
        let expected = head.digest.clone();
        drop(head);
        let store = GpuCheckpointAssetStore::new(owned.clone()).unwrap();
        let a4 = write_writer_asset(&store, "lifetime-weights", 4);
        drop(store);
        let mut save4 = make_save_with_manifest(707, 4, tiny_manifest);
        save4.assets.entries.push(a4);
        let _head = durable.compare_and_swap_loaded(&expected, &save4).unwrap().1;
        assert!(!owned.join(a1.relative_path).is_file());
        assert_eq!(count_gpu_brain_files(&owned), 2);
        drop(readers);
    }
}
