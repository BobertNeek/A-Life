//! Production art integrity and license metadata validation.

use std::{
    collections::BTreeSet,
    path::{Component, Path, PathBuf},
};

use alife_world::persistence::PortableAssetDigest;

use crate::prelude::*;
use crate::*;

pub const FVR07_PRODUCTION_ASSET_MANIFEST_RELATIVE_PATH: &str =
    "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json";
pub const FVR07_PRODUCTION_ASSET_MANIFEST_APP_RELATIVE_PATH: &str =
    "assets/production_voxel_v1/production_asset_manifest.json";
pub const FVR07_PRODUCTION_ASSET_PACK_ID: &str = "production-voxel-v1";
// Editable Blender sources and full authoring-scene GLBs are not runtime assets.

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ProductionVoxelAssetManifest {
    pub schema: String,
    pub schema_version: u16,
    pub pack_id: String,
    pub entries: Vec<ProductionVoxelAssetEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ProductionVoxelAssetEntry {
    pub asset_id: String,
    pub usage_category: String,
    pub local_path: String,
    pub digest: String,
    pub size_bytes: u64,
    pub source: String,
    pub license: String,
    pub license_ref: String,
    pub author: String,
    pub generated: bool,
    pub generator: Option<GeneratedAssetSource>,
    pub external: bool,
    pub replacement_policy: String,
    pub final_art: bool,
    pub placeholder: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct GeneratedAssetSource {
    pub tool: String,
    pub config_path: String,
    pub seed: String,
    pub date: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductionAssetValidationSummary {
    pub schema: &'static str,
    pub schema_version: u16,
    pub pack_id: String,
    pub manifest_path: PathBuf,
    pub asset_count: usize,
    pub generated_assets: usize,
    pub external_assets: usize,
    pub final_art_entries: usize,
    pub committed_asset_bytes: u64,
    pub largest_asset_bytes: u64,
}

impl ProductionAssetValidationSummary {
    pub fn validate(&self) -> Result<(), GameAppShellError> {
        if self.schema != FVR07_PRODUCTION_ASSET_MANIFEST_SCHEMA
            || self.schema_version != FVR07_PRODUCTION_ASSET_MANIFEST_SCHEMA_VERSION
            || self.pack_id != FVR07_PRODUCTION_ASSET_PACK_ID
            || self.asset_count == 0
            || self.committed_asset_bytes == 0
        {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "FVR07 production asset manifest failed validation".to_string(),
            });
        }
        Ok(())
    }

    pub fn signature_line(&self) -> String {
        format!(
            "{}:{}:{}:assets={}:generated={}:external={}:bytes={}:largest={}",
            self.schema,
            self.schema_version,
            self.pack_id,
            self.asset_count,
            self.generated_assets,
            self.external_assets,
            self.committed_asset_bytes,
            self.largest_asset_bytes,
        )
    }
}

pub fn default_production_asset_manifest_path() -> PathBuf {
    ca12_workspace_root().join(FVR07_PRODUCTION_ASSET_MANIFEST_RELATIVE_PATH)
}

pub fn production_asset_manifest_path_for_environment_manifest(environment_manifest_path: impl AsRef<Path>) -> PathBuf {
    let candidate = environment_manifest_path
        .as_ref()
        .parent()
        .map(|parent| parent.join(FVR07_PRODUCTION_ASSET_MANIFEST_APP_RELATIVE_PATH));
    match candidate {
        Some(path) if path.exists() => path,
        _ => default_production_asset_manifest_path(),
    }
}

fn production_asset_validation_root(manifest_path: &Path) -> PathBuf {
    manifest_path.ancestors().nth(5).map(Path::to_path_buf).unwrap_or_else(ca12_workspace_root)
}

pub fn validate_production_assets(
    manifest_path: impl AsRef<Path>,
) -> Result<ProductionAssetValidationSummary, GameAppShellError> {
    let manifest_path = manifest_path.as_ref();
    let manifest: ProductionVoxelAssetManifest = serde_json::from_str(&std::fs::read_to_string(manifest_path)?)?;
    let root = production_asset_validation_root(manifest_path);
    let summary = validate_production_assets_inner(&root, manifest_path, &manifest)?;
    summary.validate()?;
    Ok(summary)
}

pub(crate) fn validate_production_assets_inner(
    root: &Path,
    manifest_path: &Path,
    manifest: &ProductionVoxelAssetManifest,
) -> Result<ProductionAssetValidationSummary, GameAppShellError> {
    validate_manifest_header(manifest)?;

    let mut asset_ids = BTreeSet::new();
    let mut pre_err: Option<(usize, GameAppShellError)> = None;
    for (idx, entry) in manifest.entries.iter().enumerate() {
        if let Err(err) = validate_production_asset_entry_identity(entry, &mut asset_ids) {
            pre_err = Some((idx, err));
            break;
        }
    }
    let check_len = pre_err.as_ref().map_or(manifest.entries.len(), |(idx, _)| *idx);
    let workers =
        std::thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1).min(8).min(check_len);
    validate_production_asset_entries_parallel(root, &manifest.entries[..check_len], workers)?;
    if let Some((_, err)) = pre_err {
        return Err(err);
    }

    let mut committed_asset_bytes = 0_u64;
    let mut largest_asset_bytes = 0_u64;
    let mut generated_assets = 0_usize;
    let mut external_assets = 0_usize;
    let mut final_art_entries = 0_usize;
    for entry in &manifest.entries {
        if entry.generated {
            generated_assets += 1;
        }
        if entry.external {
            external_assets += 1;
        }
        if entry.final_art {
            final_art_entries += 1;
        }
        committed_asset_bytes = committed_asset_bytes.saturating_add(entry.size_bytes);
        largest_asset_bytes = largest_asset_bytes.max(entry.size_bytes);
    }

    Ok(ProductionAssetValidationSummary {
        schema: FVR07_PRODUCTION_ASSET_MANIFEST_SCHEMA,
        schema_version: FVR07_PRODUCTION_ASSET_MANIFEST_SCHEMA_VERSION,
        pack_id: manifest.pack_id.clone(),
        manifest_path: manifest_path.to_path_buf(),
        asset_count: manifest.entries.len(),
        generated_assets,
        external_assets,
        final_art_entries,
        committed_asset_bytes,
        largest_asset_bytes,
    })
}

fn validate_production_asset_entry_identity<'a>(
    entry: &'a ProductionVoxelAssetEntry,
    asset_ids: &mut BTreeSet<&'a str>,
) -> Result<(), GameAppShellError> {
    require_production_asset_id(&entry.asset_id)?;
    require_production_asset_id(&entry.usage_category)?;
    if !asset_ids.insert(entry.asset_id.as_str()) {
        return Err(invalid_asset("duplicate production asset id"));
    }
    Ok(())
}

fn validate_production_asset_entries_parallel(
    root: &Path,
    entries: &[ProductionVoxelAssetEntry],
    workers: usize,
) -> Result<(), GameAppShellError> {
    if entries.len() < 4 || workers <= 1 {
        for entry in entries {
            validate_production_asset_entry_contents(root, entry)?;
        }
        return Ok(());
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next_index = AtomicUsize::new(0);
    let earliest_err = AtomicUsize::new(entries.len());
    let worker_body = || -> Option<(usize, GameAppShellError)> {
        let mut local_first: Option<(usize, GameAppShellError)> = None;
        loop {
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= entries.len() || idx >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            if let Err(err) = validate_production_asset_entry_contents(root, &entries[idx]) {
                earliest_err.fetch_min(idx, Ordering::AcqRel);
                if local_first.as_ref().is_none_or(|(best, _)| idx < *best) {
                    local_first = Some((idx, err));
                }
            }
        }
        local_first
    };
    let first_err = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for _ in 1..workers {
            if let Ok(handle) =
                std::thread::Builder::new().name("alife-prod-asset-check".into()).spawn_scoped(scope, worker_body)
            {
                handles.push(handle);
            }
        }
        let mut best = worker_body();
        let mut first_panic = None;
        for handle in handles {
            match handle.join() {
                Ok(Some((idx, err))) if best.as_ref().is_none_or(|(b, _)| idx < *b) => best = Some((idx, err)),
                Ok(_) => {}
                Err(payload) => {
                    first_panic.get_or_insert(payload);
                }
            }
        }
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
        best
    });
    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(())
}

fn validate_manifest_header(manifest: &ProductionVoxelAssetManifest) -> Result<(), GameAppShellError> {
    if manifest.schema != FVR07_PRODUCTION_ASSET_MANIFEST_SCHEMA
        || manifest.schema_version != FVR07_PRODUCTION_ASSET_MANIFEST_SCHEMA_VERSION
        || manifest.pack_id != FVR07_PRODUCTION_ASSET_PACK_ID
        || manifest.entries.is_empty()
    {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: "invalid FVR07 production asset manifest header".to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
fn validate_production_asset_entry(
    root: &Path,
    entry: &ProductionVoxelAssetEntry,
    asset_ids: &mut BTreeSet<String>,
) -> Result<(), GameAppShellError> {
    require_production_asset_id(&entry.asset_id)?;
    require_production_asset_id(&entry.usage_category)?;
    if !asset_ids.insert(entry.asset_id.clone()) {
        return Err(invalid_asset("duplicate production asset id"));
    }
    validate_production_asset_entry_contents(root, entry)
}

fn validate_production_asset_entry_contents(
    root: &Path,
    entry: &ProductionVoxelAssetEntry,
) -> Result<(), GameAppShellError> {
    validate_production_asset_local_path(&entry.local_path)?;
    let path = root.join(&entry.local_path);
    if !path.is_file() {
        return Err(invalid_asset(format!("missing production asset {} at {}", entry.asset_id, entry.local_path)));
    }
    let size = std::fs::metadata(&path)?.len();
    if size == 0 || size != entry.size_bytes {
        return Err(invalid_asset(format!(
            "invalid size for production asset {} at {}. Expected {} bytes, found {size}",
            entry.asset_id, entry.local_path, entry.size_bytes
        )));
    }
    let digest = PortableAssetDigest(entry.digest.clone());
    digest.validate_format()?;
    let actual_digest = PortableAssetDigest::for_file(&path)?;
    if actual_digest != digest {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!(
                "digest mismatch for production asset {} at {}. Expected {}, got {}",
                entry.asset_id, entry.local_path, digest.0, actual_digest.0
            ),
        });
    }
    if entry.source.trim().is_empty()
        || entry.license.trim().is_empty()
        || entry.license_ref.trim().is_empty()
        || entry.author.trim().is_empty()
        || entry.replacement_policy.trim().is_empty()
        || entry.placeholder
        || entry.generated == entry.external
    {
        return Err(invalid_asset("production asset metadata is incomplete"));
    }
    if entry.generated {
        let generator =
            entry.generator.as_ref().ok_or_else(|| invalid_asset("generated asset is missing generator metadata"))?;
        validate_generated_asset_source(generator)?;
    } else if entry.generator.is_some() {
        return Err(invalid_asset("external asset cannot carry generator metadata"));
    }
    if !license_allowed(&entry.license) {
        return Err(invalid_asset("production asset has unknown or rejected license"));
    }
    Ok(())
}

fn validate_generated_asset_source(generator: &GeneratedAssetSource) -> Result<(), GameAppShellError> {
    if generator.tool.trim().is_empty() || generator.seed.trim().is_empty() || generator.date.trim().is_empty() {
        return Err(invalid_asset("generated asset source metadata is incomplete"));
    }
    validate_production_asset_local_path(&generator.config_path)?;
    Ok(())
}

fn license_allowed(license: &str) -> bool {
    matches!(
        license,
        "A-Life-Generated-Source"
            | "CC0-1.0"
            | "CC-BY-4.0"
            | "Public-Domain"
            | "MIT"
            | "Apache-2.0"
            | "BSD-2-Clause"
            | "BSD-3-Clause"
            | "Zlib"
    )
}

fn require_production_asset_id(value: &str) -> Result<(), GameAppShellError> {
    if value.is_empty()
        || value.len() > 80
        || !value.bytes().all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(invalid_asset("invalid production asset identifier"));
    }
    Ok(())
}

fn validate_production_asset_local_path(relative: &str) -> Result<(), GameAppShellError> {
    if relative.trim().is_empty() {
        return Err(invalid_asset("empty production asset path"));
    }
    let path = Path::new(relative);
    if path.is_absolute() {
        return Err(invalid_asset("absolute production asset paths are forbidden"));
    }
    for component in path.components() {
        match component {
            Component::Normal(name) => {
                let lower = name.to_string_lossy().to_ascii_lowercase();
                if matches!(lower.as_str(), "captures" | "screenshots" | ".cache" | "cache" | "target" | "artifacts") {
                    return Err(invalid_asset("production asset path points at a generated/cache artifact"));
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(invalid_asset("production asset path escapes workspace"));
            }
            Component::CurDir => {}
        }
    }
    Ok(())
}

fn invalid_asset(message: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: message.into() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_asset_manifest_validates_license_and_digest() {
        let path = default_production_asset_manifest_path();
        // The CLI and bundle tests validate the whole pack. Isolate each rejection here.
        let manifest: ProductionVoxelAssetManifest = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let root = production_asset_validation_root(&path);
        let mut entry = manifest.entries.into_iter().min_by_key(|e| e.size_bytes).unwrap();
        let check = |e: &ProductionVoxelAssetEntry| validate_production_asset_entry(&root, e, &mut BTreeSet::new());
        check(&entry).unwrap();
        let license = std::mem::replace(&mut entry.license, "unknown".into());
        assert!(check(&entry).is_err());
        entry.license = license;
        let size_bytes = entry.size_bytes;
        entry.size_bytes = 0;
        let error = check(&entry).unwrap_err().to_string();
        assert!(error.contains(&entry.local_path) && error.contains(&size_bytes.to_string()), "{error}");
        entry.size_bytes = size_bytes;
        entry.digest = format!("fnv1a64:{:016x}", u64::from_str_radix(&entry.digest[8..], 16).unwrap() ^ 1);
        let error = check(&entry).unwrap_err().to_string();
        assert!(error.contains("digest mismatch") && error.contains(&entry.local_path), "{error}");
        entry.local_path = "crates/alife_world/assets/absent-island.bin".into();
        let error = check(&entry).unwrap_err().to_string();
        assert!(error.contains(&entry.asset_id) && error.contains(&entry.local_path), "{error}");
    }

    #[test]
    fn parallel_production_asset_validation_preserves_sequential_error_order() {
        let path = default_production_asset_manifest_path();
        let bytes = std::fs::read(&path).unwrap();
        let mut manifest: ProductionVoxelAssetManifest = serde_json::from_slice(&bytes).unwrap();
        let root = production_asset_validation_root(&path);
        manifest.entries.sort_by_key(|e| e.size_bytes);
        manifest.entries.truncate(8);
        assert!(manifest.entries.len() >= 6);

        let summary = validate_production_assets_inner(&root, &path, &manifest).unwrap();
        assert_eq!(summary.asset_count, manifest.entries.len());
        validate_production_asset_entries_parallel(&root, &manifest.entries, 4).unwrap();

        // Earlier digest mismatch beats both a later duplicate ID and a later missing file.
        let mut digest_first = manifest.clone();
        let bad_hash = u64::from_str_radix(&digest_first.entries[1].digest[8..], 16).unwrap() ^ 1;
        digest_first.entries[1].digest = format!("fnv1a64:{bad_hash:016x}");
        digest_first.entries[3].local_path = "crates/alife_world/assets/missing-mid.bin".into();
        digest_first.entries[4].asset_id = digest_first.entries[0].asset_id.clone();
        digest_first.entries[5].local_path = "crates/alife_world/assets/missing-later.bin".into();
        let err = validate_production_assets_inner(&root, &path, &digest_first).unwrap_err().to_string();
        assert!(err.contains("digest mismatch") && err.contains(&digest_first.entries[1].asset_id), "{err}");
        let parallel_err =
            validate_production_asset_entries_parallel(&root, &digest_first.entries[..4], 4).unwrap_err().to_string();
        assert!(
            parallel_err.contains("digest mismatch") && parallel_err.contains(&digest_first.entries[1].asset_id),
            "{parallel_err}"
        );

        // Earlier duplicate ID beats a later missing file.
        let mut dup_first = manifest.clone();
        dup_first.entries[2].asset_id = dup_first.entries[0].asset_id.clone();
        dup_first.entries[5].local_path = "crates/alife_world/assets/missing-later.bin".into();
        let err = validate_production_assets_inner(&root, &path, &dup_first).unwrap_err().to_string();
        assert!(err.contains("duplicate production asset id"), "{err}");

        // Same-index duplicate ID beats same-index missing file, matching sequential order.
        let mut same_idx_dup = manifest.clone();
        same_idx_dup.entries[3].asset_id = same_idx_dup.entries[0].asset_id.clone();
        same_idx_dup.entries[3].local_path = "crates/alife_world/assets/missing-same.bin".into();
        let err = validate_production_assets_inner(&root, &path, &same_idx_dup).unwrap_err().to_string();
        assert!(err.contains("duplicate production asset id"), "{err}");

        // Same-index invalid asset_id beats duplicate and missing file checks.
        let mut same_idx_bad_id = manifest;
        same_idx_bad_id.entries[3].asset_id = "INVALID_ID".into();
        same_idx_bad_id.entries[3].local_path = "crates/alife_world/assets/missing-same.bin".into();
        let err = validate_production_assets_inner(&root, &path, &same_idx_bad_id).unwrap_err().to_string();
        assert!(err.contains("invalid production asset identifier"), "{err}");
    }
}
