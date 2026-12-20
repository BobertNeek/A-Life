//! Validate the configuration, saves, shader inventory, and art in the app bundle.

use std::{
    collections::BTreeSet,
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;

use crate::prelude::*;

// The renderer inventory includes per-asset provenance and license metadata.
// Keep the smaller portable runtime asset-manifest limit for save inputs.
const MAX_PRODUCTION_ASSET_MANIFEST_BYTES: u64 = 512 * 1024;
use crate::*;

pub const CA12_APP_BUNDLE_MANIFEST_FILE: &str = "app_bundle_manifest.json";

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct AppBundleManifest {
    pub schema: String,
    pub schema_version: u16,
    pub bundle_id: String,
    pub environment_manifest: String,
    pub production_voxel_asset_manifest: String,
    pub entries: Vec<AppBundleEntry>,
    pub shader_assets: Vec<ShaderAssetEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct AppBundleEntry {
    pub id: String,
    pub kind: String,
    pub relative_path: String,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ShaderAssetEntry {
    pub id: String,
    pub relative_path: String,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppBundleIngestionSummary {
    pub schema: &'static str,
    pub schema_version: u16,
    pub bundle_id: String,
    pub manifest_path: PathBuf,
    pub environment_scenarios: usize,
    pub config_entries: usize,
    pub shader_assets: usize,
    pub discovered_shader_assets: usize,
    pub production_voxel_asset_entries: usize,
    pub production_voxel_generated_assets: usize,
    pub required_entries: usize,
    /// Largest admitted file, including canonical portable saves that have no
    /// packaging byte cap. Asset sizes are checked against their manifest.
    pub largest_file_bytes: u64,
    pub largest_production_asset_bytes: u64,
    pub shader_discovery_complete: bool,
    pub player_visible_status: Vec<String>,
}

impl AppBundleIngestionSummary {
    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        if self.schema != CA12_APP_BUNDLE_MANIFEST_SCHEMA
            || self.schema_version != CA12_APP_BUNDLE_MANIFEST_SCHEMA_VERSION
            || self.bundle_id.trim().is_empty()
            || self.environment_scenarios == 0
            || self.config_entries == 0
            || self.shader_assets == 0
            || self.discovered_shader_assets == 0
            || self.shader_assets != self.discovered_shader_assets
            || self.production_voxel_asset_entries == 0
            || self.required_entries == 0
            || self.largest_production_asset_bytes == 0
            || self.largest_production_asset_bytes > self.largest_file_bytes
            || !self.shader_discovery_complete
            || self.player_visible_status.is_empty()
        {
            return Err(ScaffoldContractError::MissingPhaseData);
        }
        Ok(())
    }

    pub fn signature_line(&self) -> String {
        format!(
            "{}:{}:{}:entries={}:shaders={}/{}:production_voxel_assets={}:largest={}",
            self.schema,
            self.schema_version,
            self.bundle_id,
            self.config_entries,
            self.shader_assets,
            self.discovered_shader_assets,
            self.production_voxel_asset_entries,
            self.largest_file_bytes
        )
    }
}

pub fn ca12_workspace_root() -> PathBuf {
    // A packaged game owns the tree beside its executable, even when the
    // original checkout still exists or a shortcut sets another working directory.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().filter(|p| p.join("package_metadata.json").is_file()) {
            return root.to_path_buf();
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("alife_game_app should live under crates/")
        .to_path_buf()
}

pub(crate) fn game_app_root() -> PathBuf {
    ca12_workspace_root().join("crates/alife_game_app")
}

pub fn default_app_bundle_manifest_path() -> PathBuf {
    game_app_root().join(CA12_APP_BUNDLE_MANIFEST_FILE)
}

pub fn validate_app_bundle_manifest(
    manifest_path: impl AsRef<Path>,
) -> Result<AppBundleIngestionSummary, GameAppShellError> {
    let manifest_path = manifest_path.as_ref();
    let root = ca12_workspace_root();
    tiny_file_size(manifest_path)?;
    let manifest: AppBundleManifest = read_json(manifest_path)?;
    let summary = validate_app_bundle_manifest_inner(&root, manifest_path, &manifest)?;

    summary.validate()?;
    Ok(summary)
}

fn validate_app_bundle_manifest_inner(
    root: &Path,
    manifest_path: &Path,
    manifest: &AppBundleManifest,
) -> Result<AppBundleIngestionSummary, GameAppShellError> {
    require_schema(
        &manifest.schema,
        manifest.schema_version,
        CA12_APP_BUNDLE_MANIFEST_SCHEMA,
        CA12_APP_BUNDLE_MANIFEST_SCHEMA_VERSION,
    )?;
    require_id(&manifest.bundle_id)?;
    if manifest.entries.is_empty()
        || manifest.entries.len() > CA12_MAX_BUNDLE_ENTRIES
        || manifest.shader_assets.is_empty()
        || manifest.shader_assets.len() > CA12_MAX_BUNDLE_ENTRIES
    {
        return Err(ScaffoldContractError::MissingPhaseData.into());
    }

    let mut largest_file_bytes = tiny_file_size(manifest_path)?;
    let environment_manifest_path = resolve_workspace_path(root, &manifest.environment_manifest)?;
    largest_file_bytes = largest_file_bytes.max(tiny_file_size(&environment_manifest_path)?);
    let environment_manifest = EnvironmentManifest::from_json_file(&environment_manifest_path)?;
    environment_manifest.validate(&environment_manifest_path)?;

    let production_voxel_asset_path = resolve_workspace_path(root, &manifest.production_voxel_asset_manifest)?;
    largest_file_bytes =
        largest_file_bytes.max(bounded_file_size(&production_voxel_asset_path, MAX_PRODUCTION_ASSET_MANIFEST_BYTES)?);
    let production_voxel_assets = validate_production_assets(&production_voxel_asset_path)?;
    largest_file_bytes = largest_file_bytes.max(production_voxel_assets.largest_asset_bytes);

    let mut ids = BTreeSet::new();
    let mut required_entries = 0;
    for entry in &manifest.entries {
        validate_entry(entry, &mut ids)?;
        if entry.required {
            required_entries += 1;
        }
        let path = resolve_workspace_path(root, &entry.relative_path)?;
        if !path.exists() {
            if entry.required {
                return Err(GameAppShellError::VisibleWorldMismatch {
                    message: "required app bundle entry is missing",
                });
            }
            continue;
        }
        largest_file_bytes = largest_file_bytes.max(validate_bundle_entry_kind(entry, &path)?);
    }

    let mut shader_ids = BTreeSet::new();
    let mut declared_shader_paths = BTreeSet::new();
    for shader in &manifest.shader_assets {
        validate_shader_entry(shader, &mut shader_ids, &mut declared_shader_paths)?;
        let path = resolve_workspace_path(root, &shader.relative_path)?;
        if !path.exists() {
            if shader.required {
                return Err(GameAppShellError::VisibleWorldMismatch { message: "required shader asset is missing" });
            }
            continue;
        }
        largest_file_bytes = largest_file_bytes.max(tiny_file_size(&path)?);
    }
    let discovered_shader_paths = discover_workspace_shaders(root)?
        .into_iter()
        .map(|path| {
            path.strip_prefix(root)
                .map(|relative| relative.to_string_lossy().replace('\\', "/"))
                .map_err(|_| ScaffoldContractError::MissingPhaseData.into())
        })
        .collect::<Result<BTreeSet<_>, GameAppShellError>>()?;
    let discovered_shader_assets = discovered_shader_paths.len();
    let shader_discovery_complete = discovered_shader_paths == declared_shader_paths;

    Ok(AppBundleIngestionSummary {
        schema: CA12_APP_BUNDLE_MANIFEST_SCHEMA,
        schema_version: CA12_APP_BUNDLE_MANIFEST_SCHEMA_VERSION,
        bundle_id: manifest.bundle_id.clone(),
        manifest_path: manifest_path.to_path_buf(),
        environment_scenarios: environment_manifest.scenarios.len(),
        config_entries: manifest.entries.len(),
        shader_assets: manifest.shader_assets.len(),
        discovered_shader_assets,
        production_voxel_asset_entries: production_voxel_assets.asset_count,
        production_voxel_generated_assets: production_voxel_assets.generated_assets,
        required_entries,
        largest_file_bytes,
        largest_production_asset_bytes: production_voxel_assets.largest_asset_bytes,
        shader_discovery_complete,
        player_visible_status: vec![
            "Production configuration and saves validated.".to_string(),
            "Runtime shader inventory is complete.".to_string(),
            "The production environment is available.".to_string(),
            "Production asset integrity and licenses validated.".to_string(),
        ],
    })
}

fn validate_bundle_entry_kind(entry: &AppBundleEntry, path: &Path) -> Result<u64, GameAppShellError> {
    let bytes = match entry.kind.as_str() {
        "runtime-config" => bounded_file_size(path, CA12_MAX_BUNDLE_FILE_BYTES)?,
        "asset-manifest" => bounded_file_size(path, CA12_MAX_REFERENCED_MANIFEST_BYTES)?,
        // File saves retain complete organisms and use the typed save loader.
        // The inline save-slot transport limit does not apply to files.
        "portable-save" => std::fs::metadata(path)?.len(),
        _ => return Err(ScaffoldContractError::MissingPhaseData.into()),
    };
    match entry.kind.as_str() {
        "runtime-config" => {
            RuntimeConfig::from_json_file(path)?.validate()?;
        }
        "asset-manifest" => {
            let manifest = AssetManifest::from_json_file(path)?;
            let root = path.parent().ok_or(ScaffoldContractError::MissingPhaseData)?;
            manifest.validate_with_root(root)?;
        }
        "portable-save" => {
            let save = PortableSaveFile::from_json_file(path)?;
            let root = path.parent().ok_or(ScaffoldContractError::MissingPhaseData)?;
            save.validate_with_asset_root(root)?;
        }
        _ => return Err(ScaffoldContractError::MissingPhaseData.into()),
    }
    Ok(bytes)
}

fn validate_entry(entry: &AppBundleEntry, ids: &mut BTreeSet<String>) -> Result<(), GameAppShellError> {
    require_id(&entry.id)?;
    require_id(&entry.kind)?;
    validate_relative_path(&entry.relative_path)?;
    if !ids.insert(entry.id.clone()) {
        return Err(ScaffoldContractError::MissingPhaseData.into());
    }
    Ok(())
}

fn validate_shader_entry(
    entry: &ShaderAssetEntry,
    ids: &mut BTreeSet<String>,
    paths: &mut BTreeSet<String>,
) -> Result<(), GameAppShellError> {
    require_id(&entry.id)?;
    validate_relative_path(&entry.relative_path)?;
    if !matches!(Path::new(&entry.relative_path).extension().and_then(|s| s.to_str()), Some("wgsl" | "wesl"))
        || !ids.insert(entry.id.clone())
        || !paths.insert(entry.relative_path.replace('\\', "/"))
    {
        return Err(ScaffoldContractError::MissingPhaseData.into());
    }
    Ok(())
}

fn discover_workspace_shaders(root: &Path) -> Result<Vec<PathBuf>, GameAppShellError> {
    let mut shaders = Vec::new();
    for (dir, extension) in
        [("crates/alife_gpu_backend/shaders", "wgsl"), ("crates/alife_game_app/assets/shaders", "wesl")]
    {
        for entry in std::fs::read_dir(root.join(dir))? {
            let path = entry?.path();
            // Training appends its own private rollout module offline.
            if path.extension().is_some_and(|ext| ext == extension)
                && path.file_name().is_some_and(|name| name != "training_rollout.wgsl")
            {
                shaders.push(path);
            }
        }
    }
    shaders.sort();
    Ok(shaders)
}

fn resolve_workspace_path(root: &Path, relative: &str) -> Result<PathBuf, GameAppShellError> {
    validate_relative_path(relative)?;
    Ok(root.join(relative))
}

fn validate_relative_path(relative: &str) -> Result<(), GameAppShellError> {
    if relative.trim().is_empty() {
        return Err(ScaffoldContractError::MissingPhaseData.into());
    }
    let path = Path::new(relative);
    let bytes = relative.as_bytes();
    let has_windows_drive_prefix = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if path.is_absolute()
        || relative.starts_with('\\')
        || has_windows_drive_prefix
        || path
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(ScaffoldContractError::MissingPhaseData.into());
    }
    Ok(())
}

fn require_schema(
    actual_schema: &str,
    actual_version: u16,
    expected_schema: &str,
    expected_version: u16,
) -> Result<(), GameAppShellError> {
    if actual_schema != expected_schema || actual_version != expected_version {
        Err(ScaffoldContractError::MissingPhaseData.into())
    } else {
        Ok(())
    }
}

fn require_id(value: &str) -> Result<(), GameAppShellError> {
    if value.trim().is_empty()
        || value.contains("..")
        || value.contains("Entity(")
        || value.contains("Bevy")
        || value.contains("wgpu::")
    {
        Err(ScaffoldContractError::MissingPhaseData.into())
    } else {
        Ok(())
    }
}

fn tiny_file_size(path: &Path) -> Result<u64, GameAppShellError> {
    bounded_file_size(path, CA12_MAX_BUNDLE_FILE_BYTES)
}

fn bounded_file_size(path: &Path, max_bytes: u64) -> Result<u64, GameAppShellError> {
    let bytes = std::fs::metadata(path)?.len();
    if bytes > max_bytes {
        Err(ScaffoldContractError::MissingPhaseData.into())
    } else {
        Ok(bytes)
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, GameAppShellError> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drive_relative_paths_are_not_workspace_relative() {
        assert!(validate_relative_path("C:outside.json").is_err());
        assert!(validate_relative_path(r"\\server\share\outside.json").is_err());
    }
}
