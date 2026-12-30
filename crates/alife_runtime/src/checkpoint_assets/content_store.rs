//! Atomic content-addressed storage for portable GPU checkpoint envelopes.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use super::owned_store::AssetLease;
use super::phenotype_cache::PhenotypeCache;
use super::state_codec::{GpuBrainSidecarCapture, GpuExactCheckpointTransactionContextV1};
use alife_core::{BrainPhenotype, ExperiencePatch, PhenotypeCompilerInputs, ScaffoldContractError, SleepState};
use alife_gpu_backend::{GpuBrainHandle, GpuExactPopulationCaptureV1};
use alife_world::persistence::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetPresence, ExactCognitiveCheckpointState, GpuBrainAssetRef,
    PersistenceError, PortableAssetDigest, PortableSaveFile, GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
};
use serde::{de::DeserializeOwned, Serialize};

use crate::GameAppShellError;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn invalid(msg: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.into() }
}

// Exists only in the isolated manual encoder. After a failed private
// stage we still run the remaining codecs, but never create another file.
#[derive(Debug)]
struct RefusedStage {
    source: std::io::Error,
    missing: Mutex<BTreeMap<String, (AssetManifestEntry, alife_core::Blake3Digest)>>,
}

#[cfg(any(test, feature = "gpu-tests"))]
type StageFault = (bool, i32);

#[derive(Debug)]
pub struct GpuCheckpointAssetStore {
    root: PathBuf,
    _output_budget: Option<alife_storage::OutputBudget>,
    // Outside Windows the guard is held solely for its lifetime.
    #[cfg_attr(not(windows), allow(dead_code))]
    asset_lease: AssetLease,
    manual: Option<Box<OnceLock<RefusedStage>>>,
    #[cfg(any(test, feature = "gpu-tests"))]
    stage_fault: Option<Arc<Mutex<Option<StageFault>>>>,
    pub(super) phenotypes: PhenotypeCache,
}

// Even an internal clone is an ordinary writer. Refusals and deferred
// references belong exclusively to the encoder that encountered the fault.
impl Clone for GpuCheckpointAssetStore {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            _output_budget: self._output_budget.clone(),
            asset_lease: self.asset_lease.clone(),
            manual: None,
            #[cfg(any(test, feature = "gpu-tests"))]
            stage_fault: self.stage_fault.clone(),
            phenotypes: self.phenotypes.clone(),
        }
    }
}

/// Owns the prospective save and writer until every captured row has passed
/// the normal codecs. There is no callback, mutable caller-owned candidate,
/// or access to individual writes. An error consumes the whole transaction.
#[must_use]
pub struct ExactPopulationEncoder<'a> {
    store: GpuCheckpointAssetStore,
    save: Box<PortableSaveFile>,
    capture: &'a GpuExactPopulationCaptureV1,
    context: &'a GpuExactCheckpointTransactionContextV1,
    next: usize,
    entries: Vec<AssetManifestEntry>,
}

impl<'a> ExactPopulationEncoder<'a> {
    pub fn new(
        store: &GpuCheckpointAssetStore,
        replacement: PortableSaveFile,
        capture: &'a GpuExactPopulationCaptureV1,
        context: &'a GpuExactCheckpointTransactionContextV1,
        manual: bool,
    ) -> Result<Self, GameAppShellError> {
        if replacement.world.tick != capture.checkpoint_tick() {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        if replacement.creatures.len() != capture.rows().len() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        Ok(Self {
            store: store.encoding_store(manual),
            save: Box::new(replacement),
            capture,
            context,
            next: 0,
            entries: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_brain(
        mut self,
        handle: GpuBrainHandle,
        phenotype: &Arc<BrainPhenotype>,
        compiler_inputs: &Arc<PhenotypeCompilerInputs>,
        sleep: SleepState,
        replay_patches: &[ExperiencePatch],
        sidecars: GpuBrainSidecarCapture<'_>,
        cognitive: &ExactCognitiveCheckpointState,
    ) -> Result<Self, GameAppShellError> {
        let row = self.capture.rows().get(self.next).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let creature = &mut self.save.creatures[self.next];
        if row.identity().organism_id != handle.organism_id() || creature.organism_id != handle.organism_id() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        let mut write = self.store.capture_brain_from_exact_population_capture(
            handle,
            phenotype,
            compiler_inputs,
            sleep,
            self.capture.checkpoint_tick(),
            None,
            replay_patches,
            sidecars,
            row,
            self.context,
        )?;
        write.attach_exact_cognitive_state(&self.store, cognitive)?;
        self.entries.extend(write.manifest_entries);
        creature.gpu_brain = Some(write.save_state);
        self.next += 1;
        Ok(self)
    }

    pub fn finish(mut self) -> Result<crate::ExactPopulationEncoding, GameAppShellError> {
        if self.next != self.capture.rows().len() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        retain_current_gpu_checkpoint_manifest_entries(&mut self.save);
        merge_gpu_checkpoint_manifest_entries(&mut self.save.assets, self.entries)?;
        self.store.finish_encoding(self.save)
    }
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
        Ok(Self {
            root,
            _output_budget: output_budget,
            asset_lease,
            phenotypes: PhenotypeCache::default(),
            manual: None,
            #[cfg(any(test, feature = "gpu-tests"))]
            stage_fault: None,
        })
    }

    #[cfg(windows)]
    pub(super) fn asset_lease(&self) -> &AssetLease {
        &self.asset_lease
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn encoding_store(&self, manual: bool) -> Self {
        Self { manual: manual.then(Box::default), ..self.clone() }
    }

    pub(super) fn stage_refused(&self) -> bool {
        self.manual.as_ref().is_some_and(|slot| slot.get().is_some())
    }

    fn finish_encoding(self, save: Box<PortableSaveFile>) -> Result<crate::ExactPopulationEncoding, GameAppShellError> {
        let Some(refusal) = self.manual.and_then(|slot| slot.into_inner()) else {
            // The worker still requires full root validation in replacement_digest
            // before preparation, and CAS independently verifies before publish.
            return Ok(crate::ExactPopulationEncoding::Encoded(save));
        };
        let mut missing = refusal.missing.into_inner().map_err(|_| invalid("failed asset tracking poisoned"))?;
        // The writer created this directory before opening the failed
        // stage. Losing it, or replacing it with a link, is a second fault.
        let assets = self.root.join("gpu-brain");
        if !assets.is_dir() || !super::owned_store::has_no_reparse_ancestors(&assets) {
            return Err(invalid("GPU asset directory changed during refusal"));
        }
        let mut disk = AssetManifest::empty();
        for entry in &save.assets.entries {
            if let Some((expected, digest)) = missing.remove(&entry.asset_id) {
                if expected != *entry || !is_exact_gpu_checkpoint_writer_entry(entry) {
                    return Err(invalid("failed asset metadata changed in the rejected checkpoint"));
                }
                // Only absent, freshly generated GPU bytes are exempt. A
                // racing writer must have installed the exact same content.
                let path = self.root.join(&entry.relative_path);
                // File::open also reports NotFound for a dangling symlink.
                // An occupied name cannot be exempted as a missing file.
                match fs::symlink_metadata(&path) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error.into()),
                    Ok(meta) if !meta.is_file() => return Err(invalid("GPU asset destination is not a regular file")),
                    Ok(_) => {}
                }
                let mut file = fs::File::open(path)?;
                if alife_core::Blake3Digest::for_reader(&mut file)? != digest {
                    return Err(invalid("content-addressed GPU checkpoint collision during refusal"));
                }
            }
            disk.entries.push(entry.clone());
        }
        if !missing.is_empty() {
            return Err(invalid("failed asset is not in the rejected checkpoint"));
        }
        disk.validate_with_root(&self.root)?;
        save.validate_in_memory_contract()?;
        // Mirror PortableSaveFile::validate_inner(Some(root)). Only GPU
        // entries can be absent. Always load both independent payloads from
        // the full candidate manifest so kind and identity checks still run.
        for creature in &save.creatures {
            if creature.composite_genetics.is_some() {
                save.load_composite_genetic_birth(creature.organism_id, &self.root)?;
            }
            if creature.lifetime_state_asset.is_some() {
                save.load_creature_lifetime_state(creature.organism_id, &self.root)?;
            }
        }
        PortableAssetDigest::for_pretty_json(&save)?;
        Ok(crate::ExactPopulationEncoding::NewAssetStageFull(refusal.source))
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn fail_next_private_asset_stage_for_test(&mut self, on_sync: bool, os_code: i32) {
        self.stage_fault = Some(Arc::new(Mutex::new(Some((on_sync, os_code)))));
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn private_asset_stage_fault_pending_for_test(&self) -> bool {
        self.stage_fault.as_ref().is_some_and(|fault| fault.lock().unwrap().is_some())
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
        write_content_addressed(self, &self.root.join(&entry.relative_path), &entry, bytes)?;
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

impl RefusedStage {
    fn record_missing(&self, entry: &AssetManifestEntry, bytes: &[u8]) -> Result<(), GameAppShellError> {
        let hash = alife_core::Blake3Digest::for_bytes(bytes);
        let mut seen = self.missing.lock().map_err(|_| invalid("failed asset tracking poisoned"))?;
        if seen
            .insert(entry.asset_id.clone(), (entry.clone(), hash))
            .is_some_and(|(prior, digest)| prior != *entry || digest != hash)
        {
            return Err(invalid("content-addressed GPU checkpoint collision during refusal"));
        }
        Ok(())
    }
}

fn write_content_addressed(
    store: &GpuCheckpointAssetStore,
    path: &Path,
    entry: &AssetManifestEntry,
    bytes: &[u8],
) -> Result<(), GameAppShellError> {
    let refused = store.manual.as_ref().and_then(|slot| slot.get());
    if let Some(parent) = path.parent().filter(|_| refused.is_none()) {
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
    if let Some(refusal) = refused {
        return refusal.record_missing(entry, bytes);
    }
    let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("GPU checkpoint destination has no portable file name"))?;
    let temp = path.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&temp)?;
    // Only a write or sync on our own new file may be refused. Setup
    // failures still stop the operation. Keep normal budget and receipt handling.
    let mut prepared = false;
    let staged = (|| {
        let write = alife_storage::prepare_write_all(&temp, &mut file)?;
        prepared = true;
        #[cfg(any(test, feature = "gpu-tests"))]
        let fault = store.manual.as_ref().and_then(|_| store.stage_fault.as_ref()?.lock().unwrap().take());
        #[cfg(any(test, feature = "gpu-tests"))]
        if let Some((false, code)) = fault {
            write(&bytes[..bytes.len() / 2])?;
            return Err(std::io::Error::from_raw_os_error(code));
        }
        write(bytes)?;
        #[cfg(any(test, feature = "gpu-tests"))]
        if let Some((true, code)) = fault {
            return Err(std::io::Error::from_raw_os_error(code));
        }
        file.sync_all()
    })();
    drop(file);
    if let Err(error) = staged {
        let cleanup = alife_storage::remove_file(&temp);
        if let Some(slot) = &store.manual {
            if prepared
                && cleanup.is_ok()
                && error.kind() == std::io::ErrorKind::StorageFull
                && error.raw_os_error().is_some()
            {
                let refusal = RefusedStage { source: error, missing: Mutex::default() };
                refusal.record_missing(entry, bytes)?;
                slot.set(refusal).map_err(|_| invalid("multiple failed manual asset stages"))?;
                return Ok(());
            }
        }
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
        let result = store.encoding_store(true).write_serialized_json("activation", bytes);
        assert!(matches!(result, Err(GameAppShellError::Io(e))
            if e.kind() == std::io::ErrorKind::StorageFull && e.raw_os_error().is_none()));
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
    #[cfg(any(windows, target_os = "linux"))]
    fn private_stage_full_requires_raw_write_or_sync_and_valid_remaining_assets() {
        use crate::ExactPopulationEncoding;
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let mut store = GpuCheckpointAssetStore::new(root.path()).unwrap();
        let full = if cfg!(windows) { 112 } else { 28 };
        let specimen = current_save();
        let encode = |encoder: GpuCheckpointAssetStore| -> Result<_, GameAppShellError> {
            let mut save = specimen.clone();
            for kind in ["activation", "eligibility"] {
                let (_, entry) = encoder.write_serialized_json(kind, b"[42]")?;
                save.assets.entries.push(entry);
            }
            encoder.finish_encoding(Box::new(save))
        };
        for on_sync in [false, true] {
            store.fail_next_private_asset_stage_for_test(on_sync, full);
            let result = encode(store.encoding_store(true)).unwrap();
            assert!(matches!(result, ExactPopulationEncoding::NewAssetStageFull(e) if e.raw_os_error() == Some(full)));
            assert_eq!(fs::read_dir(root.path().join("gpu-brain")).unwrap().count(), 0);
        }
        store.fail_next_private_asset_stage_for_test(false, 5);
        assert!(
            matches!(encode(store.encoding_store(true)), Err(GameAppShellError::Io(e)) if e.raw_os_error() == Some(5))
        );
        let collision = root.path().join(writer_entry("eligibility", b"[42]").relative_path);
        alife_storage::write(&collision, b"corrupt").unwrap();
        store.fail_next_private_asset_stage_for_test(false, full);
        assert!(matches!(encode(store.encoding_store(true)), Err(GameAppShellError::InvalidProductionFrontend { .. })));
        assert_eq!(fs::read(&collision).unwrap(), b"corrupt");
        alife_storage::remove_file(&collision).unwrap();
        let ExactPopulationEncoding::Encoded(save) = encode(store.encoding_store(true)).unwrap() else { panic!() };
        save.validate_with_asset_root(root.path()).unwrap();
        let ordinary = alife_storage::TemporaryDirectory::new().unwrap();
        let ExactPopulationEncoding::Encoded(normal) =
            encode(GpuCheckpointAssetStore::new(ordinary.path()).unwrap()).unwrap()
        else {
            panic!()
        };
        normal.validate_with_asset_root(ordinary.path()).unwrap();
        assert_eq!(serde_json::to_vec_pretty(&save).unwrap(), serde_json::to_vec_pretty(&normal).unwrap());
        for entry in &save.assets.entries {
            assert_eq!(
                fs::read(root.path().join(&entry.relative_path)).unwrap(),
                fs::read(ordinary.path().join(&entry.relative_path)).unwrap()
            );
        }
    }

    #[cfg(any(windows, target_os = "linux"))]
    fn refused_stage(root: &Path) -> (GpuCheckpointAssetStore, AssetManifestEntry) {
        let mut store = GpuCheckpointAssetStore::new(root).unwrap();
        store.fail_next_private_asset_stage_for_test(false, if cfg!(windows) { 112 } else { 28 });
        let writer = store.encoding_store(true);
        let (_, entry) = writer.write_serialized_json("activation", b"[42]").unwrap();
        assert!(writer.stage_refused());
        assert!(!root.join(&entry.relative_path).exists());
        (writer, entry)
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn refusal_rejects_a_dangling_asset_destination_even_after_the_first_write_fails() {
        for fault in [true, false] {
            let root = alife_storage::TemporaryDirectory::new().unwrap();
            let collision = root.path().join(writer_entry("eligibility", b"[42]").relative_path);
            fs::create_dir_all(collision.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink("absent", &collision).unwrap();
            let mut store = GpuCheckpointAssetStore::new(root.path()).unwrap();
            if fault {
                store.fail_next_private_asset_stage_for_test(false, 28);
            }
            let writer = store.encoding_store(true);
            let mut save = current_save();
            let (_, first) = writer.write_serialized_json("activation", b"[42]").unwrap();
            assert_eq!(writer.stage_refused(), fault);
            save.assets.entries.push(first);
            let second = writer.write_serialized_json("eligibility", b"[42]");
            let result = second.and_then(|(_, entry)| {
                save.assets.entries.push(entry);
                writer.finish_encoding(Box::new(save))
            });
            assert!(result.is_err(), "an occupied name is not missing (fault={fault})");
            assert_eq!(fs::read_link(&collision).unwrap(), PathBuf::from("absent"));
            assert!(!collision.parent().unwrap().join("absent").exists());
        }
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn refusal_rejects_a_disappearing_asset_directory() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let (writer, entry) = refused_stage(root.path());
        let mut save = current_save();
        save.assets.entries.push(entry);
        fs::remove_dir(root.path().join("gpu-brain")).unwrap();
        assert!(writer.finish_encoding(Box::new(save)).is_err());
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn refusal_never_escapes_to_clones_or_an_incomplete_manifest() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let path = root.path().join("current.json");
        let (manifest, base) =
            crate::GpuDurableSaveManifest::publish_snapshot_loaded(&path, root.path(), &current_save()).unwrap();
        let before = fs::read(&path).unwrap();
        for invalid in [false, true] {
            let mut store = GpuCheckpointAssetStore::new(root.path()).unwrap();
            store.fail_next_private_asset_stage_for_test(false, if cfg!(windows) { 112 } else { 28 });
            let writer = store.encoding_store(true);
            // Exercise a stronger adversary than the public API allows.
            let early = writer.clone();
            let (_, entry) = writer.write_serialized_json("activation", b"[42]").unwrap();
            assert!(writer.stage_refused());
            let late = writer.clone();
            let mut rejected = base.save.clone();
            rejected.assets.entries.push(entry.clone());
            rejected.validate_in_memory_contract().unwrap();
            assert!(matches!(manifest.compare_and_swap(&base.digest, &rejected),
                Err(GameAppShellError::Persistence(PersistenceError::MissingRequiredAsset { asset_id, .. }))
                if asset_id == entry.asset_id));
            assert_eq!(fs::read(&path).unwrap(), before);
            if invalid {
                rejected.assets.entries.clear();
                assert!(writer.finish_encoding(Box::new(rejected)).is_err());
            } else {
                assert!(matches!(
                    writer.finish_encoding(Box::new(rejected)),
                    Ok(crate::ExactPopulationEncoding::NewAssetStageFull(_))
                ));
            }
            for (clone, kind) in [(early, "early"), (late, "late")] {
                let bytes = if invalid { b"[12]" } else { b"[11]" };
                let (_, distinct) = clone.write_serialized_json(kind, bytes).unwrap();
                assert_eq!(fs::read(root.path().join(distinct.relative_path)).unwrap(), bytes);
            }
            assert!(!root.path().join(&entry.relative_path).exists());
        }
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn refusal_rechecks_generated_and_retained_content() {
        for generated in [true, false] {
            let root = alife_storage::TemporaryDirectory::new().unwrap();
            let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
            let (_, retained) = store.write_serialized_json("eligibility", b"[43]").unwrap();
            let (writer, missing) = refused_stage(root.path());
            let path = root.path().join(if generated { &missing.relative_path } else { &retained.relative_path });
            alife_storage::write(&path, b"[99]").unwrap();
            let mut save = current_save();
            save.assets.entries.extend([missing, retained]);
            save.validate_in_memory_contract().unwrap();
            let result = writer.finish_encoding(Box::new(save));
            if generated {
                assert!(matches!(result, Err(GameAppShellError::InvalidProductionFrontend { .. })));
            } else {
                assert!(matches!(result, Err(GameAppShellError::Persistence(PersistenceError::DigestMismatch { .. }))));
            }
            assert_eq!(fs::read(path).unwrap(), b"[99]");
        }
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn refusal_checks_lifetime_kind_identity_and_summary_even_with_valid_digests() {
        use alife_world::persistence::{persist_creature_lifetime_state_asset, CreatureLifetimeStateAsset};
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let mut original = current_save();
        let (reference, entry) = persist_creature_lifetime_state_asset(
            root.path(),
            &CreatureLifetimeStateAsset {
                schema_version: 1,
                organism_id: original.creatures[0].organism_id,
                memory_records: Vec::new(),
                lifetime_weight_values: Vec::new(),
            },
        )
        .unwrap();
        original.assets.entries.push(entry);
        original.creatures[0].lifetime_state_asset = Some(reference.clone());
        original.validate_with_asset_root(root.path()).unwrap();
        let check = |mut save: PortableSaveFile| {
            let (writer, missing) = refused_stage(root.path());
            save.assets.entries.push(missing);
            save.validate_in_memory_contract().unwrap();
            writer.finish_encoding(Box::new(save))
        };
        assert!(matches!(check(original.clone()), Ok(crate::ExactPopulationEncoding::NewAssetStageFull(_))));
        let mut wrong_kind = original.clone();
        wrong_kind.assets.entries.last_mut().unwrap().kind = AssetKind::Other;
        let mut wrong_owner = original.clone();
        wrong_owner.creatures[1].lifetime_state_asset = Some(reference);
        let mut wrong_summary = original.clone();
        wrong_summary.creatures[0].weights.lifetime_consolidated_entries = 1;
        let mut generated = original;
        generated.creatures[0].lifetime_state_asset.as_mut().unwrap().asset_id =
            writer_entry("activation", b"[42]").asset_id;
        for save in [wrong_kind, wrong_owner, wrong_summary, generated] {
            assert!(matches!(
                check(save),
                Err(GameAppShellError::Persistence(PersistenceError::InvalidConfig {
                    field: "creature.lifetime_state_asset",
                    ..
                }))
            ));
        }
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn refusal_checks_composite_genome_identity_with_valid_digests() {
        use alife_world::persistence::persist_composite_genetic_birth_assets;
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let mut save = current_save();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        let foreign = save
            .world
            .organism_records
            .as_ref()
            .unwrap()
            .iter()
            .find(|record| record.genome().id != save.creatures[0].genome_id)
            .unwrap()
            .genome();
        let (reference, entries) =
            persist_composite_genetic_birth_assets(root.path(), foreign, &foundation, PhenotypeHash([1, 2, 3, 4]))
                .unwrap();
        save.creatures[0].composite_genetics = Some(reference);
        save.assets.entries.extend(entries);
        save.assets.validate_with_root(root.path()).unwrap();
        let (writer, missing) = refused_stage(root.path());
        save.assets.entries.push(missing);
        save.validate_in_memory_contract().unwrap();
        assert!(matches!(
            writer.finish_encoding(Box::new(save)),
            Err(GameAppShellError::Persistence(PersistenceError::InvalidConfig {
                field: "creature.composite_genetics",
                message: "composite genome identity does not match creature or foundation",
            }))
        ));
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
