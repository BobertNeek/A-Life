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
    manual: Option<Box<OnceLock<RefusedStage>>>,
    #[cfg(any(test, feature = "gpu-tests"))]
    stage_fault: Option<Arc<Mutex<Option<StageFault>>>>,
    pub(super) phenotypes: PhenotypeCache,
}

impl Clone for GpuCheckpointAssetStore {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            _output_budget: self._output_budget.clone(),
            manual: None,
            #[cfg(any(test, feature = "gpu-tests"))]
            stage_fault: self.stage_fault.clone(),
            phenotypes: self.phenotypes.clone(),
        }
    }
}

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
        Ok(Self {
            root,
            _output_budget: output_budget,
            phenotypes: PhenotypeCache::default(),
            manual: None,
            #[cfg(any(test, feature = "gpu-tests"))]
            stage_fault: None,
        })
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
            return Ok(crate::ExactPopulationEncoding::Encoded(save));
        };
        let mut missing = refusal.missing.into_inner().map_err(|_| invalid("failed asset tracking poisoned"))?;
        let mut disk = AssetManifest::empty();
        for entry in &save.assets.entries {
            if let Some((expected, digest)) = missing.remove(&entry.asset_id) {
                if expected != *entry || !is_exact_gpu_checkpoint_writer_entry(entry) {
                    return Err(invalid("failed asset metadata changed in the rejected checkpoint"));
                }
                let path = self.root.join(&entry.relative_path);
                if !path.try_exists()? {
                    continue;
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

pub fn retain_current_gpu_checkpoint_manifest_entries(save: &mut PortableSaveFile) {
    let mut keep: BTreeSet<&str> = BTreeSet::new();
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
    match alife_storage::hard_link(&temp, path) {
        Ok(()) => {
            alife_storage::remove_file(&temp)?;
            #[cfg(unix)]
            if let Some(parent) = path.parent() {
                fs::File::open(parent)?.sync_all()?;
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let matches = file_equals_bytes(path, bytes);
            let cleanup = alife_storage::remove_file(&temp);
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
            let _ = alife_storage::remove_file(&temp);
            Err(e.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialized_json_preserves_float_bits_and_rejects_corrupt_existing_content() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
        let value = [-0.0_f32, f32::from_bits(1), f32::MAX];
        let bytes = serde_json::to_vec(&value).unwrap();
        assert!(store.write_serialized_json("../invalid", &bytes).is_err());
        let (reference, entry) = store.write_serialized_json("float-state", &bytes).unwrap();
        assert_eq!(store.write_json("float-state", &value).unwrap(), (reference.clone(), entry.clone()));
        let mut manifest = AssetManifest::empty();
        manifest.entries.push(entry.clone());
        let (restored, stored): ([f32; 3], _) = store.read_json(&manifest, &reference).unwrap();
        assert_eq!(restored.map(f32::to_bits), value.map(f32::to_bits));
        assert_eq!(stored, bytes);
        let path = root.path().join(&entry.relative_path);
        alife_storage::write(&path, b"corrupt-existing-content").unwrap();
        assert!(store.write_serialized_json("float-state", &bytes).is_err());
        assert!(store.read_json::<[f32; 3]>(&manifest, &reference).is_err());
    }
}
