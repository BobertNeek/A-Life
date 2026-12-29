//! Atomic content-addressed storage for portable GPU checkpoint envelopes.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::owned_store::AssetLease;
use super::phenotype_cache::PhenotypeCache;
use alife_world::persistence::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetPresence, GpuBrainAssetRef, PersistenceError,
    PortableAssetDigest, PortableSaveFile, GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
};
use serde::{de::DeserializeOwned, Serialize};

use crate::GameAppShellError;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn invalid(msg: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.into() }
}

#[derive(Debug, Clone)]
pub struct GpuCheckpointAssetStore {
    root: PathBuf,
    _output_budget: Option<alife_storage::OutputBudget>,
    // Outside Windows the guard is held solely for its lifetime.
    #[cfg_attr(not(windows), allow(dead_code))]
    asset_lease: AssetLease,
    pub(super) phenotypes: PhenotypeCache,
}

impl PartialEq for GpuCheckpointAssetStore {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root && self._output_budget == other._output_budget
    }
}

impl Eq for GpuCheckpointAssetStore {}

impl GpuCheckpointAssetStore {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, GameAppShellError> {
        let root = root.into();
        if root.as_os_str().is_empty() {
            return Err(invalid("GPU checkpoint asset root is empty"));
        }
        let output_budget = alife_storage::budget_for(&root)?;
        let asset_lease = AssetLease::acquire_shared(&root)?;
        Ok(Self { root, _output_budget: output_budget, asset_lease, phenotypes: PhenotypeCache::default() })
    }

    #[cfg(windows)]
    pub(super) fn asset_lease(&self) -> &AssetLease {
        &self.asset_lease
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn write_json<T: Serialize>(
        &self,
        kind: &'static str,
        value: &T,
    ) -> Result<(GpuBrainAssetRef, AssetManifestEntry), GameAppShellError> {
        validate_kind(kind)?;
        self.write_serialized_json(kind, &serde_json::to_vec(value)?)
    }

    pub(super) fn write_serialized_json(
        &self,
        kind: &'static str,
        bytes: &[u8],
    ) -> Result<(GpuBrainAssetRef, AssetManifestEntry), GameAppShellError> {
        validate_kind(kind)?;
        let digest = PortableAssetDigest::for_bytes(bytes);
        let suffix = digest
            .0
            .strip_prefix("fnv1a64:")
            .ok_or_else(|| invalid("GPU checkpoint digest did not use the portable digest ABI"))?;
        let asset_id = format!("gpu-brain.{kind}.{suffix}");
        let relative_path = format!("gpu-brain/{kind}-{suffix}.json");
        write_content_addressed(&self.root.join(&relative_path), bytes)?;
        let size_bytes =
            u64::try_from(bytes.len()).map_err(|_| invalid("GPU checkpoint asset length overflowed u64"))?;
        let asset_ref = GpuBrainAssetRef { asset_id: asset_id.clone(), digest: digest.clone() };
        asset_ref.validate()?;
        let entry = AssetManifestEntry {
            asset_id,
            kind: AssetKind::Other,
            relative_path,
            digest,
            presence: AssetPresence::Required,
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            size_bytes: Some(size_bytes),
            provenance: Some(format!("gpu-checkpoint:{kind}")),
        };
        Ok((asset_ref, entry))
    }

    pub(crate) fn read_verified_bytes(
        &self,
        manifest: &AssetManifest,
        asset_ref: &GpuBrainAssetRef,
    ) -> Result<Vec<u8>, GameAppShellError> {
        asset_ref.validate()?;
        let entry = manifest
            .entries
            .iter()
            .find(|e| e.asset_id == asset_ref.asset_id)
            .ok_or_else(|| PersistenceError::MissingAssetReference { asset_id: asset_ref.asset_id.clone() })?;
        if entry.digest != asset_ref.digest
            || entry.presence != AssetPresence::Required
            || entry.schema_version != GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
        {
            return Err(PersistenceError::InvalidAssetManifest {
                asset_id: asset_ref.asset_id.clone(),
                message: "GPU checkpoint reference does not match its required manifest entry",
            }
            .into());
        }
        let bytes = fs::read(self.root.join(&entry.relative_path))?;
        let actual = PortableAssetDigest::for_bytes(&bytes);
        if actual != asset_ref.digest {
            return Err(PersistenceError::DigestMismatch {
                asset_id: asset_ref.asset_id.clone(),
                expected: asset_ref.digest.0.clone(),
                actual: actual.0,
            }
            .into());
        }
        if entry.size_bytes.is_some_and(|expected| expected != bytes.len() as u64) {
            return Err(PersistenceError::InvalidAssetManifest {
                asset_id: asset_ref.asset_id.clone(),
                message: "GPU checkpoint asset size does not match its manifest entry",
            }
            .into());
        }
        Ok(bytes)
    }

    pub(crate) fn read_json<T: DeserializeOwned>(
        &self,
        manifest: &AssetManifest,
        asset_ref: &GpuBrainAssetRef,
    ) -> Result<(T, Vec<u8>), GameAppShellError> {
        let bytes = self.read_verified_bytes(manifest, asset_ref)?;
        Ok((serde_json::from_slice(&bytes)?, bytes))
    }
}

pub fn merge_gpu_checkpoint_manifest_entries(
    manifest: &mut AssetManifest,
    entries: impl IntoIterator<Item = AssetManifestEntry>,
) -> Result<(), GameAppShellError> {
    let mut existing =
        manifest.entries.iter().enumerate().map(|(i, e)| (e.asset_id.clone(), i)).collect::<BTreeMap<_, _>>();
    for entry in entries {
        if let Some(&i) = existing.get(&entry.asset_id) {
            if manifest.entries[i] != entry {
                return Err(PersistenceError::InvalidAssetManifest {
                    asset_id: entry.asset_id,
                    message: "content-addressed GPU asset id maps to different metadata",
                }
                .into());
            }
            continue;
        }
        existing.insert(entry.asset_id.clone(), manifest.entries.len());
        manifest.entries.push(entry);
    }
    manifest.entries.sort_by(|l, r| l.asset_id.cmp(&r.asset_id));
    Ok(())
}

/// Removes stale entries emitted by the GPU checkpoint writer while preserving
/// every asset referenced by the current save and every entry owned elsewhere.
pub fn retain_current_gpu_checkpoint_manifest_entries(save: &mut PortableSaveFile) {
    let mut keep: BTreeSet<&str> =
        save.generated_weight_asset_refs.iter().chain(&save.etf_prototype_asset_refs).map(String::as_str).collect();
    for c in &save.creatures {
        keep.extend(c.weights.generated_weight_asset_id.as_deref());
        if let Some(g) = &c.composite_genetics {
            keep.insert(&g.creature_genome_asset_id);
            keep.insert(&g.foundation_asset_id);
        }
        if let Some(l) = &c.lifetime_state_asset {
            keep.insert(&l.asset_id);
        }
        if let Some(b) = &c.gpu_brain {
            keep.extend(b.asset_references().into_iter().map(|a| a.asset_id.as_str()));
        }
    }
    save.assets.entries.retain(|e| keep.contains(e.asset_id.as_str()) || !is_exact_gpu_checkpoint_writer_entry(e));
}

pub(super) fn is_exact_gpu_checkpoint_writer_entry(e: &AssetManifestEntry) -> bool {
    if e.kind != AssetKind::Other
        || e.presence != AssetPresence::Required
        || e.schema_version != GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
        || e.size_bytes.is_none()
        || e.digest.validate_format().is_err()
    {
        return false;
    }
    let Some(kind) = e.provenance.as_deref().and_then(|p| p.strip_prefix("gpu-checkpoint:")) else { return false };
    let Some(suffix) = e.digest.0.strip_prefix("fnv1a64:") else { return false };
    validate_kind(kind).is_ok()
        && e.asset_id.strip_prefix("gpu-brain.").and_then(|s| s.strip_prefix(kind)).and_then(|s| s.strip_prefix('.'))
            == Some(suffix)
        && e.relative_path
            .strip_prefix("gpu-brain/")
            .and_then(|s| s.strip_prefix(kind))
            .and_then(|s| s.strip_prefix('-'))
            .and_then(|s| s.strip_suffix(".json"))
            == Some(suffix)
}

fn validate_kind(kind: &str) -> Result<(), GameAppShellError> {
    if kind.is_empty()
        || kind.len() > 48
        || !kind.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(invalid("GPU checkpoint asset kind is not a bounded lowercase identifier"));
    }
    Ok(())
}

pub(super) fn file_equals_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<bool> {
    let mut file = fs::File::open(path)?;
    file_handle_equals_bytes(&mut file, bytes)
}

pub(super) fn file_handle_equals_bytes(file: &mut fs::File, bytes: &[u8]) -> std::io::Result<bool> {
    if file.metadata()?.len() != u64::try_from(bytes.len()).unwrap_or(u64::MAX) {
        return Ok(false);
    }
    let mut buf = [0_u8; 64 * 1024];
    let mut offset = 0usize;
    loop {
        let read = match file.read(&mut buf) {
            Ok(0) => return Ok(offset == bytes.len()),
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        let Some(end) = offset.checked_add(read) else {
            return Ok(false);
        };
        if end > bytes.len() || buf[..read] != bytes[offset..end] {
            return Ok(false);
        }
        offset = end;
    }
}

fn write_content_addressed(path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    match fs::File::open(path) {
        Ok(mut file) => {
            return if file_handle_equals_bytes(&mut file, bytes)? {
                Ok(())
            } else {
                Err(invalid(format!("content-addressed GPU checkpoint collision at {}", path.display())))
            };
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("GPU checkpoint destination has no portable file name"))?;
    let temp = path.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&temp)?;
    let staged = alife_storage::write_all(&temp, &mut file, bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = staged {
        let _ = alife_storage::remove_file(&temp);
        return Err(error.into());
    }
    publish_temporary_content_addressed(&temp, path, bytes)
}

fn publish_temporary_content_addressed(temp: &Path, path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    match alife_storage::hard_link(temp, path) {
        Ok(()) => {
            alife_storage::remove_file(temp)?;
            sync_parent(path)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let matches = file_equals_bytes(path, bytes);
            let cleanup = alife_storage::remove_file(temp);
            match matches {
                Ok(true) => {
                    cleanup?;
                    Ok(())
                }
                Ok(false) => Err(invalid(format!("content-addressed GPU checkpoint collision at {}", path.display()))),
                Err(re) => Err(re.into()),
            }
        }
        Err(e) => {
            let _ = alife_storage::remove_file(temp);
            Err(e.into())
        }
    }
}

fn sync_parent(path: &Path) -> Result<(), GameAppShellError> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        fs::File::open(parent)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{BrainScaleTier, FoundationWeightAsset, PhenotypeHash, SensorProfile};
    use alife_world::{
        create_canonical_new_game,
        persistence::{
            AssetManifest, CompositeGeneticSaveRef, CreatureLifetimeStateSaveRef, PortableSaveFile, RuntimeConfig,
        },
        CanonicalNewGameConfig,
    };

    #[test]
    fn serialized_json_preserves_float_bits_and_rejects_corrupt_existing_content() {
        let nonce = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("alife-serialized-json-integrity-{}-{nonce}", std::process::id()));
        let store = GpuCheckpointAssetStore::new(&root).unwrap();
        let value = [-0.0_f32, f32::from_bits(1), f32::MAX];
        let bytes = serde_json::to_vec(&value).unwrap();
        assert!(store.write_serialized_json("../invalid", &bytes).is_err());
        assert!(!root.exists());
        let (reference, entry) = store.write_serialized_json("float-state", &bytes).unwrap();
        assert_eq!(store.write_json("float-state", &value).unwrap(), (reference.clone(), entry.clone()));
        let mut manifest = AssetManifest::empty();
        manifest.entries.push(entry.clone());
        let (restored, stored): ([f32; 3], _) = store.read_json(&manifest, &reference).unwrap();
        assert_eq!(restored.map(f32::to_bits), value.map(f32::to_bits));
        assert_eq!(stored, bytes);
        let path = root.join(&entry.relative_path);
        alife_storage::write(&path, b"corrupt-existing-content").unwrap();
        assert!(store.write_serialized_json("float-state", &bytes).is_err());
        assert!(store.read_json::<[f32; 3]>(&manifest, &reference).is_err());
        assert_eq!(fs::read(path).unwrap(), b"corrupt-existing-content");
        alife_storage::remove_dir_all(root).unwrap();
    }

    fn current_save() -> PortableSaveFile {
        let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        let game = create_canonical_new_game(&CanonicalNewGameConfig::phase3(73_129, 4).unwrap(), &foundation).unwrap();
        PortableSaveFile::from_headless_world(
            "current-gpu-manifest-filter",
            &game.world,
            RuntimeConfig::deterministic_default(game.world.seed(), BrainScaleTier::Nano512),
            AssetManifest::empty(),
            game.creatures,
        )
        .unwrap()
    }

    fn writer_entry(kind: &'static str, payload: &[u8]) -> AssetManifestEntry {
        let digest = PortableAssetDigest::for_bytes(payload);
        let suffix = digest.0.strip_prefix("fnv1a64:").unwrap();
        AssetManifestEntry {
            asset_id: format!("gpu-brain.{kind}.{suffix}"),
            kind: AssetKind::Other,
            relative_path: format!("gpu-brain/{kind}-{suffix}.json"),
            digest,
            presence: AssetPresence::Required,
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            size_bytes: Some(payload.len() as u64),
            provenance: Some(format!("gpu-checkpoint:{kind}")),
        }
    }

    #[test]
    fn current_manifest_filter_retains_independent_creature_roots_and_shared_content() {
        let mut save = current_save();
        let (shared, stale) = (writer_entry("shared", b"shared"), writer_entry("stale", b"stale"));
        let comp = writer_entry("composite-foundation", b"composite-foundation");
        let life = writer_entry("lifetime-state", b"lifetime-state");
        let c = &mut save.creatures[0];
        c.weights.generated_weight_asset_id = Some(shared.asset_id.clone());
        c.composite_genetics = Some(CompositeGeneticSaveRef {
            schema_version: 1,
            creature_genome_asset_id: shared.asset_id.clone(),
            foundation_asset_id: comp.asset_id.clone(),
            phenotype_hash: PhenotypeHash([1, 2, 3, 4]),
        });
        c.lifetime_state_asset =
            Some(CreatureLifetimeStateSaveRef { schema_version: 1, asset_id: life.asset_id.clone() });
        save.assets = AssetManifest {
            entries: vec![shared.clone(), stale, comp.clone(), life.clone()],
            ..AssetManifest::empty()
        };
        retain_current_gpu_checkpoint_manifest_entries(&mut save);
        assert_eq!(save.assets.entries, vec![shared, comp, life]);
    }

    #[test]
    fn storage_full_removes_only_the_failed_checkpoint_stage_and_allows_store_retry() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let assets = root.path().join("gpu-brain");
        fs::create_dir(&assets).unwrap();
        let other = assets.join(".other.json.1.1.tmp");
        alife_storage::write(&other, b"keep").unwrap();

        let bytes = b"[1,2,3]";
        // Budget both names during hard-link publication. Hold that space until the retry.
        let required = 2 * bytes.len() as u64;
        let budget = alife_storage::OutputBudget::register(root.path(), 4 + required).unwrap();
        let held = budget.reserve(required).unwrap();
        let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
        let error = store.write_serialized_json("activation", bytes).unwrap_err();
        assert!(matches!(error, GameAppShellError::Io(e) if e.kind() == std::io::ErrorKind::StorageFull));
        assert_eq!(fs::read(&other).unwrap(), b"keep");
        assert_eq!(fs::read_dir(&assets).unwrap().count(), 1);

        drop(held);
        let (_, entry) = store.write_serialized_json("activation", bytes).unwrap();
        assert_eq!(fs::read(root.path().join(entry.relative_path)).unwrap(), bytes);
        assert_eq!(fs::read(&other).unwrap(), b"keep");
        assert_eq!(fs::read_dir(&assets).unwrap().count(), 2);
    }

    #[test]
    fn raced_content_addressed_publication_never_replaces_existing_bytes() {
        let nonce = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("alife-content-addressed-race-{}-{nonce}", std::process::id()));
        if root.exists() {
            alife_storage::remove_dir_all(&root).unwrap();
        }
        fs::create_dir_all(&root).unwrap();
        let (dest, temp) = (root.join("asset.json"), root.join("asset.tmp"));
        alife_storage::write(&dest, b"existing-authority").unwrap();
        alife_storage::write(&temp, b"racing-candidate").unwrap();
        assert!(publish_temporary_content_addressed(&temp, &dest, b"racing-candidate").is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"existing-authority");
        assert!(!temp.exists());
        alife_storage::remove_dir_all(root).unwrap();
    }
}
