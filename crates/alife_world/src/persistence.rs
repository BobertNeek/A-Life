//! Portable saves, runtime configuration, and asset manifests.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

use alife_core::{
    BodyEventDelta, BrainCapacityClass, BrainScaleTier, ContractError, ContractError::InvalidId, ContractResult,
    CreatureGenome, FoundationWeightAsset, GenomeId, HomeostaticSnapshot, MemoryId, OrganismId, PhenotypeCompiler,
    PhenotypeHash, PolicyBackend, SchemaVersions, SensorProfile, Tick, UtteranceId, Validate, WorldEntityId,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    appearance::CreatureAppearanceGenome,
    ecology::EcologyState,
    habitat::{HabitatAuthority, HabitatAuthorityError, HabitatId},
    headless::{HeadlessWorld, WorldObject, WorldObjectKind},
    organism::WorldOrganismRecord,
    persistent_voxel::{migrated_voxel_backend_for_world, PersistentVoxelProfileId, PersistentVoxelWorldSaveState},
    AudibleUtterance,
};

mod gpu_brain;
pub use gpu_brain::*;
mod gpu_brain_vnext;
pub use gpu_brain_vnext::*;
mod atomic_save;

pub const P34_SAVE_FILE_SCHEMA: &str = "alife.p34.save_file.v1";
pub const P34_SAVE_FILE_SCHEMA_VERSION: u16 = SchemaVersions::CURRENT.save.0;
pub const P34_RUNTIME_CONFIG_SCHEMA: &str = "alife.p34.runtime_config.v1";
pub const P34_RUNTIME_CONFIG_SCHEMA_VERSION: u16 = 1;
pub const P34_ASSET_MANIFEST_SCHEMA: &str = "alife.p34.asset_manifest.v1";
pub const P34_ASSET_MANIFEST_SCHEMA_VERSION: u16 = 1;
pub const BRAIN_POLICY_CONFIG_SCHEMA_VERSION: u16 = 1;
pub const FVR06_GPU_RUNTIME_STATE_SCHEMA: &str = "alife.fvr06.gpu_runtime_state.v1";
pub const FVR06_GPU_RUNTIME_STATE_SCHEMA_VERSION: u16 = 1;
pub const WORLD_OBJECT_SAVE_SCHEMA_VERSION: u16 = 2;

#[derive(Debug, Error)]
pub enum PersistenceError {
    #[error("schema mismatch: expected '{expected}', got '{actual}'")]
    Schema { expected: &'static str, actual: String },
    #[error("schema version mismatch for {schema}: expected {expected}, got {actual}")]
    SchemaVersion { schema: &'static str, expected: u16, actual: u16 },
    #[error("core contract violation: {0}")]
    Contract(#[from] ContractError),
    #[error("habitat authority violation: {0}")]
    Habitat(#[from] HabitatAuthorityError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid config field {field}: {message}")]
    InvalidConfig { field: &'static str, message: &'static str },
    #[error("invalid asset manifest entry {asset_id}: {message}")]
    InvalidAssetManifest { asset_id: String, message: &'static str },
    #[error("missing required asset {asset_id} at {path:?}")]
    MissingRequiredAsset { asset_id: String, path: PathBuf },
    #[error("digest mismatch for {asset_id}: expected {expected}, got {actual}")]
    DigestMismatch { asset_id: String, expected: String, actual: String },
    #[error("asset reference {asset_id} is not present in the manifest")]
    MissingAssetReference { asset_id: String },
}

fn cfg_err(field: &'static str, message: &'static str) -> PersistenceError {
    PersistenceError::InvalidConfig { field, message }
}
fn manifest_err(asset_id: impl Into<String>, message: &'static str) -> PersistenceError {
    PersistenceError::InvalidAssetManifest { asset_id: asset_id.into(), message }
}
fn require_cfg(cond: bool, field: &'static str, message: &'static str) -> Result<(), PersistenceError> {
    if cond {
        Ok(())
    } else {
        Err(cfg_err(field, message))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PortableAssetDigest(pub String);

pub(crate) struct Fnv1aWriter(u64);
impl Fnv1aWriter {
    pub(crate) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn push(&mut self, byte: u8) {
        self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.push(byte);
        }
    }
    pub(crate) fn finish(self) -> u64 {
        self.0
    }
}
impl std::io::Write for Fnv1aWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl PortableAssetDigest {
    pub fn for_bytes(bytes: &[u8]) -> Self {
        let mut hash = Fnv1aWriter::new();
        hash.update(bytes);
        Self(format!("fnv1a64:{:016x}", hash.finish()))
    }
    pub fn for_pretty_json<T: Serialize + ?Sized>(value: &T) -> Result<Self, serde_json::Error> {
        let mut hash = Fnv1aWriter::new();
        serde_json::to_writer_pretty(&mut hash, value)?;
        Ok(Self(format!("fnv1a64:{:016x}", hash.finish())))
    }
    pub fn for_file(path: &Path) -> Result<Self, PersistenceError> {
        Self::for_open_file(path, &mut fs::File::open(path)?)
    }
    fn for_open_file(path: &Path, file: &mut fs::File) -> Result<Self, PersistenceError> {
        use std::io::{BufRead, BufReader};
        let (mut hash, mut reader) = (Fnv1aWriter::new(), BufReader::with_capacity(256 * 1024, file));
        if is_portable_text_asset(path) {
            let mut cr = false;
            loop {
                let bytes = reader.fill_buf()?;
                if bytes.is_empty() {
                    break;
                }
                if !cr && !bytes.contains(&b'\r') {
                    hash.update(bytes);
                } else {
                    for &byte in bytes {
                        if cr && byte != b'\n' {
                            hash.push(b'\r');
                        }
                        cr = byte == b'\r';
                        if !cr {
                            hash.push(byte);
                        }
                    }
                }
                let len = bytes.len();
                reader.consume(len);
            }
            if cr {
                hash.push(b'\r');
            }
        } else {
            std::io::copy(&mut reader, &mut hash)?;
        }
        Ok(Self(format!("fnv1a64:{:016x}", hash.finish())))
    }
    pub fn validate_format(&self) -> Result<(), PersistenceError> {
        let valid = self
            .0
            .strip_prefix("fnv1a64:")
            .is_some_and(|hex| hex.len() == 16 && hex.chars().all(|ch| ch.is_ascii_hexdigit()));
        if valid {
            Ok(())
        } else {
            Err(manifest_err("<digest>", "digest must use fnv1a64:<16-hex> format"))
        }
    }
}

fn is_portable_text_asset(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(),
        Some("json" | "toml" | "ron" | "txt" | "md")
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssetKind {
    GeneratedWeights,
    CompositeGenome,
    FoundationWeights,
    LifetimeState,
    EtfPrototypes,
    ScenarioConfig,
    ExampleWorld,
    SemanticGaussian,
    PackedLog,
    BenchmarkReport,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssetPresence {
    Required,
    Optional,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetManifestEntry {
    pub asset_id: String,
    pub kind: AssetKind,
    pub relative_path: String,
    pub digest: PortableAssetDigest,
    pub presence: AssetPresence,
    pub schema_version: u16,
    pub size_bytes: Option<u64>,
    pub provenance: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetManifest {
    pub schema: String,
    pub schema_version: u16,
    pub entries: Vec<AssetManifestEntry>,
}

impl AssetManifest {
    pub fn empty() -> Self {
        Self {
            schema: P34_ASSET_MANIFEST_SCHEMA.into(),
            schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        let text = fs::read_to_string(path)?;
        peek_schema(&text, P34_ASSET_MANIFEST_SCHEMA, P34_ASSET_MANIFEST_SCHEMA_VERSION)?;
        Ok(serde_json::from_str(&text)?)
    }
    pub fn validate_in_memory(&self) -> Result<(), PersistenceError> {
        require_named_schema(
            &self.schema,
            P34_ASSET_MANIFEST_SCHEMA,
            self.schema_version,
            P34_ASSET_MANIFEST_SCHEMA_VERSION,
        )?;
        let mut ids = BTreeSet::new();
        for entry in &self.entries {
            entry.validate_in_memory()?;
            bail_if!(!ids.insert(entry.asset_id.as_str()), manifest_err(&entry.asset_id, "duplicate asset id"));
        }
        Ok(())
    }
    pub fn validate_with_root(&self, root: impl AsRef<Path>) -> Result<(), PersistenceError> {
        require_named_schema(
            &self.schema,
            P34_ASSET_MANIFEST_SCHEMA,
            self.schema_version,
            P34_ASSET_MANIFEST_SCHEMA_VERSION,
        )?;
        let root = root.as_ref();
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(8)
            .min(self.entries.len());
        if self.entries.len() < 4 || workers <= 1 {
            let mut ids = BTreeSet::new();
            for entry in &self.entries {
                entry.validate(root)?;
                bail_if!(!ids.insert(entry.asset_id.as_str()), manifest_err(&entry.asset_id, "duplicate asset id"));
            }
            return Ok(());
        }
        self.validate_entries_parallel(root, workers)
    }
    fn validate_entries_parallel(&self, root: &Path, workers: usize) -> Result<(), PersistenceError> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let entries = &self.entries;
        let (next_index, earliest_err) = (AtomicUsize::new(0), AtomicUsize::new(entries.len()));
        let worker_body = || -> Option<(usize, PersistenceError)> {
            let mut local_first: Option<(usize, PersistenceError)> = None;
            loop {
                let idx = next_index.fetch_add(1, Ordering::Relaxed);
                if idx >= entries.len() || idx >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                if let Err(err) = entries[idx].validate(root) {
                    earliest_err.fetch_min(idx, Ordering::AcqRel);
                    if local_first.as_ref().is_none_or(|(best, _)| idx < *best) {
                        local_first = Some((idx, err));
                    }
                }
            }
            local_first
        };
        let first_err = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers.saturating_sub(1)).map(|_| scope.spawn(worker_body)).collect();
            let mut best = worker_body();
            for h in handles {
                if let Some((idx, err)) = h.join().expect("asset manifest validation worker panicked") {
                    if best.as_ref().is_none_or(|(b, _)| idx < *b) {
                        best = Some((idx, err));
                    }
                }
            }
            best
        });
        let stop_at = first_err.as_ref().map_or(entries.len(), |(idx, _)| *idx);
        let mut ids = BTreeSet::new();
        for entry in &entries[..stop_at] {
            bail_if!(!ids.insert(entry.asset_id.as_str()), manifest_err(&entry.asset_id, "duplicate asset id"));
        }
        match first_err {
            Some((_, err)) => Err(err),
            None => Ok(()),
        }
    }
    pub fn contains_asset(&self, asset_id: &str) -> bool {
        self.entries.iter().any(|e| e.asset_id == asset_id)
    }
    fn entry(&self, asset_id: &str) -> Result<&AssetManifestEntry, PersistenceError> {
        self.entries
            .iter()
            .find(|e| e.asset_id == asset_id)
            .ok_or_else(|| PersistenceError::MissingAssetReference { asset_id: asset_id.into() })
    }
}

impl AssetManifestEntry {
    fn validate_in_memory(&self) -> Result<(), PersistenceError> {
        bail_if!(
            self.asset_id.is_empty() || self.schema_version == 0,
            manifest_err(&self.asset_id, "asset id and schema version are required")
        );
        self.digest.validate_format()?;
        validate_relative_path(&self.asset_id, Path::new(&self.relative_path))
    }
    fn validate(&self, root: &Path) -> Result<(), PersistenceError> {
        self.validate_in_memory()?;
        let path = root.join(Path::new(&self.relative_path));
        let mut file = match fs::File::open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return match self.presence {
                    AssetPresence::Required => {
                        Err(PersistenceError::MissingRequiredAsset { asset_id: self.asset_id.clone(), path })
                    }
                    AssetPresence::Optional => Ok(()),
                };
            }
            Err(e) => return Err(e.into()),
        };
        if let Some(expected) = self.size_bytes {
            bail_if!(
                file.metadata()?.len() != expected,
                manifest_err(&self.asset_id, "asset size metadata does not match file")
            );
        }
        self.verify_reads("manifest", || {
            use std::io::Seek;
            file.rewind()?;
            Ok(PortableAssetDigest::for_open_file(&path, &mut file)?)
        })
    }

    // Raw compact JSON is the GPU asset ABI. Verify the actual buffer
    // that will be decoded, even after the manifest pass.
    pub fn read_checkpoint_bytes(&self, root: &Path) -> Result<Vec<u8>, PersistenceError> {
        use std::io::{Read, Seek};
        self.validate_in_memory()?;
        let mut file = fs::File::open(root.join(&self.relative_path))?;
        let mut bytes = Vec::new();
        self.verify_reads("decode", || {
            file.rewind()?;
            bytes.clear();
            file.read_to_end(&mut bytes)?;
            bail_if!(
                self.size_bytes.is_some_and(|n| n != bytes.len() as u64),
                manifest_err(&self.asset_id, "GPU checkpoint asset size does not match its manifest entry")
            );
            Ok(PortableAssetDigest::for_bytes(&bytes))
        })?;
        Ok(bytes)
    }

    fn verify_reads(
        &self,
        stage: &str,
        mut read: impl FnMut() -> Result<PortableAssetDigest, PersistenceError>,
    ) -> Result<(), PersistenceError> {
        let actual = read()?;
        if actual == self.digest {
            return Ok(());
        }
        // Never switch handles, repair the file, or derive an expected digest
        // from disk. Only a transient read with two full matches may recover.
        if self.asset_id.starts_with("gpu-brain.") {
            let second = read()?;
            let confirmed = second == self.digest && read()? == self.digest;
            eprintln!(
                "checkpoint integrity stage={stage} asset={} expected={} initial={} reread={} confirmed={confirmed}",
                self.asset_id, self.digest.0, actual.0, second.0
            );
            if confirmed {
                return Ok(());
            }
        }
        Err(PersistenceError::DigestMismatch {
            asset_id: self.asset_id.clone(),
            expected: self.digest.0.clone(),
            actual: actual.0,
        })
    }
}

#[test]
fn checkpoint_transient_read_requires_two_full_matches() {
    let good = PortableAssetDigest::for_bytes(b"{}");
    let bad = PortableAssetDigest::for_bytes(b"[]");
    let entry = AssetManifestEntry {
        asset_id: "gpu-brain.phenotype.fixture".into(),
        relative_path: "gpu-brain/test.json".into(),
        digest: good.clone(),
        size_bytes: Some(2),
        schema_version: 1,
        presence: AssetPresence::Required,
        kind: AssetKind::Other,
        provenance: None,
    };
    for (reads, ok) in [([&bad, &good, &good], true), ([&bad, &bad, &good], false), ([&bad, &good, &bad], false)] {
        let mut iter = reads.into_iter();
        assert_eq!(entry.verify_reads("fixture", || Ok(iter.next().unwrap().clone())).is_ok(), ok);
    }
}

pub fn persist_composite_genetic_birth_assets(
    root: impl AsRef<Path>,
    creature_genome: &CreatureGenome,
    foundation: &FoundationWeightAsset,
    phenotype_hash: PhenotypeHash,
) -> Result<(CompositeGeneticSaveRef, Vec<AssetManifestEntry>), PersistenceError> {
    creature_genome.validate_contract()?;
    composite_birth_profile(creature_genome, foundation)?;
    require_cfg(phenotype_hash.0 != [0; 4], "composite_genetics.phenotype_hash", "phenotype hash must be nonzero")?;
    let genome_entry = persist_content_addressed_asset(
        root.as_ref(),
        AssetKind::CompositeGenome,
        "composite-genomes",
        "json",
        &serde_json::to_vec_pretty(creature_genome)?,
        "authoritative composite CreatureGenome",
    )?;
    let foundation_entry = persist_content_addressed_asset(
        root.as_ref(),
        AssetKind::FoundationWeights,
        "foundations",
        "alife-foundation",
        &foundation.encode_canonical()?,
        "required immutable neural foundation",
    )?;
    let reference = CompositeGeneticSaveRef {
        schema_version: 1,
        creature_genome_asset_id: genome_entry.asset_id.clone(),
        foundation_asset_id: foundation_entry.asset_id.clone(),
        phenotype_hash,
    };
    Ok((reference, vec![genome_entry, foundation_entry]))
}

fn composite_birth_profile(
    genome: &CreatureGenome,
    foundation: &FoundationWeightAsset,
) -> Result<SensorProfile, PersistenceError> {
    let inherited = genome.n2048_foundation_candidate.as_ref();
    if foundation.manifest().sensor_profile().uses_gaze_motion()
        || inherited.is_some_and(|a| a.manifest().sensor_profile().uses_gaze_motion())
    {
        require_cfg(
            inherited == Some(foundation),
            "creature.composite_genetics",
            "motion birth requires its exact inherited foundation",
        )?;
        return Ok(SensorProfile::GroundedTerrainMotionV3);
    }
    Ok(SensorProfile::GroundedObjectSlotsV1)
}

pub fn persist_creature_lifetime_state_asset(
    root: impl AsRef<Path>,
    state: &CreatureLifetimeStateAsset,
) -> Result<(CreatureLifetimeStateSaveRef, AssetManifestEntry), PersistenceError> {
    state.validate()?;
    let entry = persist_content_addressed_asset(
        root.as_ref(),
        AssetKind::LifetimeState,
        "lifetime-state",
        "json",
        &serde_json::to_vec_pretty(state)?,
        "non-genetic creature lifetime memory and weights",
    )?;
    Ok((CreatureLifetimeStateSaveRef { schema_version: 1, asset_id: entry.asset_id.clone() }, entry))
}

fn persist_content_addressed_asset(
    root: &Path,
    kind: AssetKind,
    directory: &str,
    extension: &str,
    bytes: &[u8],
    provenance: &str,
) -> Result<AssetManifestEntry, PersistenceError> {
    bail_if!(bytes.is_empty(), manifest_err(directory, "content-addressed asset cannot be empty"));
    let digest = PortableAssetDigest::for_bytes(bytes);
    let suffix = digest
        .0
        .strip_prefix("fnv1a64:")
        .ok_or_else(|| manifest_err(directory, "content-addressed asset digest is malformed"))?;
    let relative_path = format!("assets/{directory}/{suffix}.{extension}");
    let path = root.join(&relative_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if path.exists() {
        if fs::read(&path)? != bytes {
            return Err(PersistenceError::DigestMismatch {
                asset_id: format!("{directory}-{suffix}"),
                expected: digest.0.clone(),
                actual: PortableAssetDigest::for_file(&path)?.0,
            });
        }
    } else {
        alife_storage::write(&path, bytes)?;
    }
    Ok(AssetManifestEntry {
        asset_id: format!("{directory}-{suffix}"),
        kind,
        relative_path,
        digest,
        presence: AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(bytes.len() as u64),
        provenance: Some(provenance.into()),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainPolicyConfig {
    pub schema_version: u16,
    pub policy: PolicyBackend,
}

impl BrainPolicyConfig {
    pub const fn offline_cpu_training() -> Self {
        Self { schema_version: 2, policy: PolicyBackend::NeuralClosedLoopCpu }
    }
    fn validate(self) -> Result<(), PersistenceError> {
        let expected =
            if self.policy == PolicyBackend::NeuralClosedLoopCpu { 2 } else { BRAIN_POLICY_CONFIG_SCHEMA_VERSION };
        if self.schema_version != expected {
            return Err(PersistenceError::SchemaVersion {
                schema: "alife.brain_policy_config.v1",
                expected,
                actual: self.schema_version,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureFlagConfig {
    pub school_enabled: bool,
    pub semantic_adapter_enabled: bool,
    pub gpu_backend_enabled: bool,
    pub offline_tools_required: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchoolConfig {
    pub teacher_enabled: bool,
    pub curriculum_id: Option<String>,
    pub save_teacher_private_state: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticAdapterConfig {
    pub provider: Option<String>,
    pub required: bool,
    pub fake_provider_allowed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuLimitsConfig {
    pub max_storage_buffers: u32,
    pub neural_budget_ms: f32,
    pub no_active_gameplay_readback: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeAdapterIdentity {
    pub adapter_name: Option<String>,
    pub backend_api: Option<String>,
    pub adapter_type: Option<String>,
    pub driver: Option<String>,
    pub driver_info: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeResidencySlots {
    pub hot_slots: u16,
    pub warm_slots: u16,
    pub cold_slots: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeClassBucketAllocation {
    pub brain_class: BrainScaleTier,
    pub hot_slots: u16,
    pub warm_slots: u16,
    pub cold_slots: u16,
    pub max_creatures: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuRuntimeActiveProfileCaps {
    pub target_fps: u16,
    pub target_frame_ms: f32,
    pub renderer_reserve_ms: f32,
    pub gpu_neural_budget_ms: f32,
    pub neural_heap_mb: u32,
    pub staging_readback_budget_kib: u32,
    pub chunk_activation_radius: u16,
    pub active_chunk_cap: u16,
    pub vfx_budget: String,
    pub adaptive_throttling_order: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeShaderAbiVersions {
    pub shader_manifest: Vec<String>,
    pub abi_manifest: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeAuthorityState {
    pub authoritative: bool,
    pub failure_stops_learned_actions: bool,
    pub finite_rejections: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeSafeCheckpoint {
    pub save_id: String,
    pub world_tick: Tick,
    pub sealed_patch_boundary: bool,
    pub checkpoint_label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuRuntimeSaveState {
    pub schema: String,
    pub schema_version: u16,
    pub requested_backend_mode: String,
    pub selected_backend_mode: String,
    pub adapter_identity: GpuRuntimeAdapterIdentity,
    pub validation_profile: String,
    pub brain_residency_slots: GpuRuntimeResidencySlots,
    pub class_bucket_allocations: Vec<GpuRuntimeClassBucketAllocation>,
    pub active_profile_caps: GpuRuntimeActiveProfileCaps,
    pub shader_abi_versions: GpuRuntimeShaderAbiVersions,
    pub authority: GpuRuntimeAuthorityState,
    pub last_safe_checkpoint: GpuRuntimeSafeCheckpoint,
    pub unavailable_reason: Option<String>,
    pub selected_scale_profile: String,
    pub compact_action_readback_bytes_per_creature: u32,
    pub no_active_bulk_readback: bool,
}

impl GpuRuntimeSaveState {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        require_named_schema(
            &self.schema,
            FVR06_GPU_RUNTIME_STATE_SCHEMA,
            self.schema_version,
            FVR06_GPU_RUNTIME_STATE_SCHEMA_VERSION,
        )?;
        let backend_ok = self.requested_backend_mode == "GpuAuthoritative"
            && if self.authority.authoritative {
                self.selected_backend_mode == "GpuAuthoritative" && self.unavailable_reason.is_none()
            } else {
                self.selected_backend_mode == "Unavailable"
                    && self.unavailable_reason.as_deref().is_some_and(|r| !r.trim().is_empty())
            };
        require_cfg(
            !self.requested_backend_mode.trim().is_empty()
                && !self.selected_backend_mode.trim().is_empty()
                && !self.validation_profile.trim().is_empty()
                && !self.selected_scale_profile.trim().is_empty()
                && !self.class_bucket_allocations.is_empty()
                && !self.shader_abi_versions.shader_manifest.is_empty()
                && !self.shader_abi_versions.abi_manifest.is_empty()
                && !self.last_safe_checkpoint.save_id.trim().is_empty()
                && !self.last_safe_checkpoint.checkpoint_label.trim().is_empty()
                && self.last_safe_checkpoint.sealed_patch_boundary
                && backend_ok
                && self.authority.failure_stops_learned_actions
                && self.no_active_bulk_readback,
            "gpu_runtime",
            "GPU runtime descriptor is incomplete",
        )?;
        require_cfg(
            !self.authority.authoritative
                || (self.adapter_identity.adapter_name.as_deref().is_some_and(|s| !s.is_empty())
                    && self.adapter_identity.backend_api.as_deref().is_some_and(|s| !s.is_empty())),
            "gpu_runtime.adapter_identity",
            "selected GPU backend requires adapter name and API",
        )?;
        require_cfg(
            self.brain_residency_slots.hot_slots > 0 && self.brain_residency_slots.warm_slots > 0,
            "gpu_runtime.brain_residency_slots",
            "runtime residency slots must include hot and warm brains",
        )?;
        let caps = &self.active_profile_caps;
        require_cfg(
            [caps.target_frame_ms, caps.renderer_reserve_ms, caps.gpu_neural_budget_ms]
                .into_iter()
                .all(|v| v.is_finite() && v > 0.0),
            "gpu_runtime.active_profile_caps",
            "profile timing caps must be finite and positive",
        )?;
        require_cfg(
            caps.target_fps > 0
                && caps.neural_heap_mb > 0
                && caps.staging_readback_budget_kib > 0
                && caps.chunk_activation_radius > 0
                && caps.active_chunk_cap > 0
                && !caps.vfx_budget.trim().is_empty()
                && !caps.adaptive_throttling_order.is_empty(),
            "gpu_runtime.active_profile_caps",
            "profile caps must record frame, heap, chunk, staging, and throttle budgets",
        )?;
        for a in &self.class_bucket_allocations {
            require_cfg(
                a.brain_class.neuron_count().is_some()
                    && a.max_creatures > 0
                    && a.hot_slots.saturating_add(a.warm_slots) > 0,
                "gpu_runtime.class_bucket_allocations",
                "class buckets require a canonical brain class and active slots",
            )?;
        }
        require_cfg(
            self.compact_action_readback_bytes_per_creature > 0
                && self.compact_action_readback_bytes_per_creature
                    <= caps.staging_readback_budget_kib.saturating_mul(1024),
            "gpu_runtime.compact_action_readback_bytes_per_creature",
            "compact action readback budget must be bounded and nonzero",
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoggingConfig {
    pub enabled: bool,
    pub max_side_buffer_bytes: u64,
    pub relative_log_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeConfig {
    pub schema: String,
    pub schema_version: u16,
    pub deterministic_seed: u64,
    pub brain_class: BrainScaleTier,
    pub benchmark_population_tier: u16,
    pub brain_policy: BrainPolicyConfig,
    pub features: FeatureFlagConfig,
    pub school: SchoolConfig,
    pub semantic: SemanticAdapterConfig,
    pub gpu_limits: GpuLimitsConfig,
    pub logging: LoggingConfig,
    pub asset_root: String,
    pub save_root: String,
}

impl RuntimeConfig {
    pub fn deterministic_default(deterministic_seed: u64, brain_class: BrainScaleTier) -> Self {
        Self {
            schema: P34_RUNTIME_CONFIG_SCHEMA.into(),
            schema_version: P34_RUNTIME_CONFIG_SCHEMA_VERSION,
            deterministic_seed,
            brain_class,
            benchmark_population_tier: 1,
            brain_policy: BrainPolicyConfig {
                schema_version: BRAIN_POLICY_CONFIG_SCHEMA_VERSION,
                policy: PolicyBackend::NeuralClosedLoopGpu,
            },
            features: FeatureFlagConfig {
                school_enabled: false,
                semantic_adapter_enabled: false,
                gpu_backend_enabled: false,
                offline_tools_required: false,
            },
            school: SchoolConfig { teacher_enabled: false, curriculum_id: None, save_teacher_private_state: false },
            semantic: SemanticAdapterConfig { provider: None, required: false, fake_provider_allowed: true },
            gpu_limits: GpuLimitsConfig {
                max_storage_buffers: 16,
                neural_budget_ms: 4.0,
                no_active_gameplay_readback: true,
            },
            logging: LoggingConfig { enabled: true, max_side_buffer_bytes: 4 * 1024 * 1024, relative_log_path: None },
            asset_root: "assets".into(),
            save_root: "saves".into(),
        }
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        let text = fs::read_to_string(path)?;
        peek_schema(&text, P34_RUNTIME_CONFIG_SCHEMA, P34_RUNTIME_CONFIG_SCHEMA_VERSION)?;
        Ok(serde_json::from_str(&text)?)
    }
    pub fn validate(&self) -> Result<(), PersistenceError> {
        require_named_schema(
            &self.schema,
            P34_RUNTIME_CONFIG_SCHEMA,
            self.schema_version,
            P34_RUNTIME_CONFIG_SCHEMA_VERSION,
        )?;
        require_cfg(self.deterministic_seed != 0, "deterministic_seed", "seed must be nonzero for reproducible saves")?;
        require_cfg(
            self.brain_class.neuron_count().is_some(),
            "brain_class",
            "portable default config requires a canonical brain class",
        )?;
        require_cfg(
            self.benchmark_population_tier > 0,
            "benchmark_population_tier",
            "benchmark tier population must be nonzero",
        )?;
        self.brain_policy.validate()?;
        require_cfg(
            !(self.brain_policy.policy == PolicyBackend::NeuralClosedLoopCpu && self.features.gpu_backend_enabled),
            "brain_policy",
            "offline CPU execution cannot request a GPU backend",
        )?;
        require_cfg(
            !self.features.offline_tools_required,
            "features.offline_tools_required",
            "offline tools cannot be runtime prerequisites",
        )?;
        require_cfg(
            !(self.school.teacher_enabled && !self.features.school_enabled),
            "school.teacher_enabled",
            "teacher requires school feature flag",
        )?;
        require_cfg(
            !self.school.save_teacher_private_state,
            "school.save_teacher_private_state",
            "teacher-private state is not part of portable saves",
        )?;
        require_cfg(
            !(self.semantic.required && self.semantic.provider.is_none()),
            "semantic.provider",
            "required semantic provider must be named",
        )?;
        require_cfg(
            self.gpu_limits.max_storage_buffers > 0
                && self.gpu_limits.neural_budget_ms.is_finite()
                && self.gpu_limits.neural_budget_ms > 0.0,
            "gpu_limits",
            "GPU limits must be finite and positive",
        )?;
        require_cfg(
            self.gpu_limits.no_active_gameplay_readback,
            "gpu_limits.no_active_gameplay_readback",
            "portable configs must preserve no-readback policy",
        )?;
        require_cfg(
            self.logging.max_side_buffer_bytes > 0,
            "logging.max_side_buffer_bytes",
            "side buffer cap must be nonzero",
        )?;
        if let Some(path) = &self.logging.relative_log_path {
            validate_relative_path("logging.relative_log_path", Path::new(path))?;
        }
        validate_relative_path("asset_root", Path::new(&self.asset_root))?;
        validate_relative_path("save_root", Path::new(&self.save_root))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedMind {
    pub homeostasis: HomeostaticSnapshot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SavedWeights {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generated_weight_asset_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureSaveState {
    pub organism_id: OrganismId,
    pub genome_id: GenomeId,
    pub brain_class: BrainScaleTier,
    pub development_tick: Tick,
    #[serde(default)]
    pub appearance: CreatureAppearanceGenome,
    pub mind: SavedMind,
    pub weights: SavedWeights,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub composite_genetics: Option<CompositeGeneticSaveRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lifetime_state_asset: Option<CreatureLifetimeStateSaveRef>,
    #[serde(default)]
    pub gpu_brain: Option<GpuBrainSaveState>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompositeGeneticSaveRef {
    pub schema_version: u16,
    pub creature_genome_asset_id: String,
    pub foundation_asset_id: String,
    pub phenotype_hash: PhenotypeHash,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatureLifetimeStateSaveRef {
    pub schema_version: u16,
    pub asset_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatureLifetimeMemoryRecord {
    pub memory_id: MemoryId,
    pub source_organism_id: OrganismId,
    pub value_q16: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureLifetimeWeightValue {
    pub synapse_index: u32,
    pub value: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureLifetimeStateAsset {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub memory_records: Vec<CreatureLifetimeMemoryRecord>,
    pub lifetime_weight_values: Vec<CreatureLifetimeWeightValue>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedCompositeGeneticBirth {
    pub creature_genome: CreatureGenome,
    pub foundation: FoundationWeightAsset,
    pub phenotype_hash: PhenotypeHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldSaveState {
    pub seed: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disable_age_death: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guided_evolution_v1: Option<crate::GuidedEvolutionStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<crate::TerrainBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain_state: Option<crate::TerrainState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub island_climate: Option<crate::IslandClimate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub island_life: Option<crate::IslandLife>,
    pub tick: Tick,
    pub next_entity_id: u64,
    pub next_organism_id: u64,
    pub next_spawn_sequence: u64,
    pub next_utterance_id: u64,
    pub objects: Vec<WorldObject>,
    pub last_touched_entities: Vec<WorldEntityId>,
    #[serde(default)]
    pub audible_utterances: Vec<AudibleUtterance>,
    #[serde(default)]
    pub last_creature_utterance_ticks: Vec<(OrganismId, Tick)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delivered_utterance_ticks: Vec<(OrganismId, UtteranceId, Tick)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub last_peer_reply_ticks: Vec<(OrganismId, Tick)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub peer_pushes: BTreeMap<u64, crate::PeerPush>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pending_player_care: BTreeMap<u64, BodyEventDelta>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub last_player_care: BTreeMap<u64, crate::PlayerCareReceipt>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub last_familiarity: BTreeMap<u64, crate::PlayerFamiliarity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_scent_familiarity: Vec<crate::PeerScentFamiliarityRecord>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ingestion_observations: BTreeMap<u64, crate::IngestionObservation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_hold: Option<crate::headless::player_hand::PlayerHold>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_player_gift: Option<WorldEntityId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub toy_rolls: BTreeMap<u64, [f32; 2]>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pressure_gates: BTreeMap<u64, crate::PressureGate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organism_records: Option<Vec<WorldOrganismRecord>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_actor_ids: Option<Vec<OrganismId>>,
    #[serde(default)]
    pub ecology: EcologyState,
    #[serde(default)]
    pub voxel_backend: Option<PersistentVoxelWorldSaveState>,
    #[serde(default)]
    pub habitats: HabitatAuthority,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortableSaveFile {
    pub schema: String,
    pub schema_version: u16,
    pub save_id: String,
    pub deterministic_seed: u64,
    pub config: RuntimeConfig,
    #[serde(default)]
    pub gpu_runtime: Option<GpuRuntimeSaveState>,
    pub assets: AssetManifest,
    pub world: WorldSaveState,
    pub creatures: Vec<CreatureSaveState>,
}

impl PortableSaveFile {
    pub fn from_headless_world(
        save_id: impl Into<String>,
        world: &HeadlessWorld,
        config: RuntimeConfig,
        assets: AssetManifest,
        creatures: Vec<CreatureSaveState>,
    ) -> Result<Self, PersistenceError> {
        let mut world_state = world.save_state();
        world_state.populate_default_habitat_memberships_if_unassigned(&creatures)?;
        world_state.voxel_backend = Some(
            migrated_voxel_backend_for_world(&world_state, PersistentVoxelProfileId::MinimumSettings30x30)
                .map_err(PersistenceError::Contract)?,
        );
        Ok(Self {
            schema: P34_SAVE_FILE_SCHEMA.into(),
            schema_version: P34_SAVE_FILE_SCHEMA_VERSION,
            save_id: save_id.into(),
            deterministic_seed: world.seed(),
            config,
            gpu_runtime: None,
            assets,
            world: world_state,
            creatures,
        })
    }
    pub fn from_json_str(text: &str) -> Result<Self, PersistenceError> {
        let mut save: Self = match serde_json::from_str(text) {
            Ok(save) => save,
            Err(err) => {
                peek_schema(text, P34_SAVE_FILE_SCHEMA, P34_SAVE_FILE_SCHEMA_VERSION)?;
                return Err(err.into());
            }
        };
        require_named_schema(&save.schema, P34_SAVE_FILE_SCHEMA, save.schema_version, P34_SAVE_FILE_SCHEMA_VERSION)?;
        save.world.objects.sort_by(|l, r| l.id.raw().cmp(&r.id.raw()).then_with(|| l.label.cmp(&r.label)));
        if let Some(records) = &mut save.world.organism_records {
            records.sort_unstable_by_key(|r| r.organism_id().raw());
        }
        save.world.validate_organism_records()?;
        Ok(save)
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        Self::from_json_str(&fs::read_to_string(path)?)
    }
    pub fn to_json_string_pretty(&self) -> Result<String, PersistenceError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), PersistenceError> {
        atomic_save::write(path.as_ref(), self)
    }
    pub fn validate_with_asset_root(&self, root: impl AsRef<Path>) -> Result<(), PersistenceError> {
        self.validate_inner(Some(root.as_ref()))
    }
    pub fn validate_in_memory_contract(&self) -> Result<(), PersistenceError> {
        self.validate_inner(None)
    }
    fn validate_inner(&self, root: Option<&Path>) -> Result<(), PersistenceError> {
        require_named_schema(&self.schema, P34_SAVE_FILE_SCHEMA, self.schema_version, P34_SAVE_FILE_SCHEMA_VERSION)?;
        require_cfg(
            !self.save_id.is_empty() && self.deterministic_seed != 0,
            "save_id/deterministic_seed",
            "save id and deterministic seed are required",
        )?;
        require_cfg(
            self.deterministic_seed == self.world.seed && self.deterministic_seed == self.config.deterministic_seed,
            "deterministic_seed",
            "save, world, and config seeds must agree",
        )?;
        self.config.validate()?;
        if let Some(gpu_runtime) = &self.gpu_runtime {
            self.validate_gpu_runtime_state(gpu_runtime)?;
        }
        match root {
            Some(root) => self.assets.validate_with_root(root)?,
            None => self.assets.validate_in_memory()?,
        }
        self.world.validate()?;
        for c in &self.creatures {
            c.validate(&self.assets, self.world.seed)?;
            if let Some(root) = root {
                if c.composite_genetics.is_some() {
                    self.load_composite_genetic_birth(c.organism_id, root)?;
                }
                if c.lifetime_state_asset.is_some() {
                    self.load_creature_lifetime_state(c.organism_id, root)?;
                }
            }
        }
        self.validate_creature_summaries_against_organism_records()?;
        self.world.habitats.validate_at_tick(&creature_ids(&self.creatures)?, self.world.tick)?;
        Ok(())
    }
    fn validate_creature_summaries_against_organism_records(&self) -> Result<(), PersistenceError> {
        let Some(records) = &self.world.organism_records else { return Ok(()) };
        if self.creatures.is_empty() {
            return Ok(());
        }
        let mut by_id = BTreeMap::new();
        for record in records {
            by_id.entry(record.organism_id().raw()).and_modify(|e| *e = None).or_insert(Some(record));
        }
        for c in &self.creatures {
            let Some(Some(r)) = by_id.get(&c.organism_id.raw()) else {
                return Err(cfg_err(
                    "creature.organism_id",
                    "creature summary must match exactly one world organism record",
                ));
            };
            let bio = r.biochemistry();
            let mismatch = if c.genome_id != r.genome().id {
                "creature.genome_id"
            } else if c.brain_class.default_class_id() != r.genome().foundation.brain_class_id {
                "creature.brain_class"
            } else if c.mind.homeostasis.tick != bio.tick {
                "creature.mind.homeostasis.tick"
            } else if c.mind.homeostasis != bio.homeostasis {
                "creature.mind.homeostasis"
            } else if c.development_tick != bio.development.last_update_tick {
                "creature.development_tick"
            } else {
                continue;
            };
            return Err(cfg_err(mismatch, "creature summary disagrees with world organism record"));
        }
        Ok(())
    }
    pub fn load_composite_genetic_birth(
        &self,
        organism_id: OrganismId,
        root: impl AsRef<Path>,
    ) -> Result<LoadedCompositeGeneticBirth, PersistenceError> {
        let creature = self.creature(organism_id)?;
        let reference = creature.composite_genetics.as_ref().ok_or_else(|| {
            cfg_err("creature.composite_genetics", "creature has no composite genetic asset reference")
        })?;
        reference.validate(&self.assets)?;
        let (genome_entry, foundation_entry) = (
            self.assets.entry(&reference.creature_genome_asset_id)?,
            self.assets.entry(&reference.foundation_asset_id)?,
        );
        require_cfg(
            genome_entry.kind == AssetKind::CompositeGenome && foundation_entry.kind == AssetKind::FoundationWeights,
            "creature.composite_genetics",
            "composite genome and foundation asset kinds must match",
        )?;
        let creature_genome: CreatureGenome =
            serde_json::from_slice(&fs::read(root.as_ref().join(&genome_entry.relative_path))?)?;
        creature_genome.validate_contract()?;
        let foundation =
            FoundationWeightAsset::decode_canonical(&fs::read(root.as_ref().join(&foundation_entry.relative_path))?)?;
        let manifest = foundation.manifest();
        require_cfg(
            creature_genome.id == creature.genome_id
                && creature_genome.foundation.foundation_id == manifest.foundation_id().raw()
                && u32::from(creature_genome.foundation.version) == manifest.foundation_version().raw()
                && creature_genome.foundation.compatibility_family_id == manifest.compatibility_family_id().raw(),
            "creature.composite_genetics",
            "composite genome identity does not match creature or foundation",
        )?;
        let expressed = creature_genome.express()?;
        let development =
            expressed.development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks)))?;
        let capacity = BrainCapacityClass::production_for_id(creature_genome.foundation.brain_class_id)?;
        let profile = composite_birth_profile(&creature_genome, &foundation)?;
        let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
            &expressed.brain_genome,
            &capacity,
            &development,
            profile,
            &foundation,
        )?;
        require_cfg(
            phenotype.phenotype_hash() == reference.phenotype_hash,
            "creature.composite_genetics.phenotype_hash",
            "restored composite genome phenotype hash does not match save",
        )?;
        Ok(LoadedCompositeGeneticBirth { creature_genome, foundation, phenotype_hash: phenotype.phenotype_hash() })
    }
    pub fn load_creature_lifetime_state(
        &self,
        organism_id: OrganismId,
        root: impl AsRef<Path>,
    ) -> Result<CreatureLifetimeStateAsset, PersistenceError> {
        let creature = self.creature(organism_id)?;
        let reference = creature.lifetime_state_asset.as_ref().ok_or_else(|| {
            cfg_err("creature.lifetime_state_asset", "creature has no lifetime-state asset reference")
        })?;
        reference.validate(&self.assets)?;
        let entry = self.assets.entry(&reference.asset_id)?;
        require_cfg(
            entry.kind == AssetKind::LifetimeState,
            "creature.lifetime_state_asset",
            "lifetime-state reference has the wrong asset kind",
        )?;
        let bytes = fs::read(root.as_ref().join(&entry.relative_path))?;
        let actual = PortableAssetDigest::for_bytes(&bytes);
        if actual != entry.digest {
            return Err(PersistenceError::DigestMismatch {
                asset_id: entry.asset_id.clone(),
                expected: entry.digest.0.clone(),
                actual: actual.0,
            });
        }
        let state: CreatureLifetimeStateAsset = serde_json::from_slice(&bytes)?;
        state.validate()?;
        require_cfg(
            state.organism_id == organism_id,
            "creature.lifetime_state_asset",
            "lifetime state belongs to a different organism",
        )?;
        Ok(state)
    }
    fn creature(&self, organism_id: OrganismId) -> Result<&CreatureSaveState, PersistenceError> {
        self.creatures
            .iter()
            .find(|c| c.organism_id == organism_id)
            .ok_or_else(|| cfg_err("creature.organism_id", "save has no creature with the requested organism id"))
    }
    pub fn restore_headless_world(&self) -> Result<HeadlessWorld, PersistenceError> {
        self.validate_creature_summaries_against_organism_records()?;
        self.world.habitats.validate_at_tick(&creature_ids(&self.creatures)?, self.world.tick)?;
        self.world.restore()
    }
    pub fn replace_headless_world_snapshot(&mut self, world: &HeadlessWorld) -> Result<(), PersistenceError> {
        self.exchange_headless_world_snapshot(world).map(drop)
    }
    pub fn exchange_headless_world_snapshot(
        &mut self,
        world: &HeadlessWorld,
    ) -> Result<WorldSaveState, PersistenceError> {
        require_cfg(
            world.seed() == self.deterministic_seed && world.seed() == self.config.deterministic_seed,
            "deterministic_seed",
            "replacement world must preserve the save seed",
        )?;
        let mut candidate = world.save_state();
        candidate.voxel_backend = self.world.voxel_backend.clone();
        candidate.populate_default_habitat_memberships_if_unassigned(&self.creatures)?;
        candidate.validate()?;
        let previous = std::mem::replace(&mut self.world, candidate);
        if let Some(gpu_runtime) = self.gpu_runtime.as_mut() {
            gpu_runtime.last_safe_checkpoint.world_tick = self.world.tick;
        }
        Ok(previous)
    }
    pub fn require_voxel_backend(&self) -> Result<&PersistentVoxelWorldSaveState, PersistenceError> {
        let backend = self
            .world
            .voxel_backend
            .as_ref()
            .ok_or_else(|| cfg_err("world.voxel_backend", "save is missing required voxel_backend"))?;
        backend.validate().map_err(PersistenceError::Contract)?;
        Ok(backend)
    }
    pub fn into_migrated_voxel_backend(
        mut self,
        profile_id: PersistentVoxelProfileId,
    ) -> Result<Self, PersistenceError> {
        if self.world.voxel_backend.as_ref().is_none_or(|b| b.profile_id != profile_id) {
            self.world.voxel_backend =
                Some(migrated_voxel_backend_for_world(&self.world, profile_id).map_err(PersistenceError::Contract)?);
        }
        Ok(self)
    }
    pub fn with_gpu_runtime_state(&self, gpu_runtime: GpuRuntimeSaveState) -> Result<Self, PersistenceError> {
        self.clone().into_gpu_runtime_state(gpu_runtime)
    }
    pub fn into_gpu_runtime_state(mut self, gpu_runtime: GpuRuntimeSaveState) -> Result<Self, PersistenceError> {
        self.validate_gpu_runtime_state(&gpu_runtime)?;
        self.gpu_runtime = Some(gpu_runtime);
        Ok(self)
    }
    fn validate_gpu_runtime_state(&self, gpu_runtime: &GpuRuntimeSaveState) -> Result<(), PersistenceError> {
        gpu_runtime.validate()?;
        require_cfg(
            gpu_runtime.last_safe_checkpoint.save_id == self.save_id
                && gpu_runtime.last_safe_checkpoint.world_tick == self.world.tick,
            "gpu_runtime.last_safe_checkpoint",
            "GPU runtime checkpoint must match save id and world tick",
        )
    }
}

impl CreatureSaveState {
    pub fn from_record(
        record: &WorldOrganismRecord,
        brain_class: BrainScaleTier,
        appearance: CreatureAppearanceGenome,
    ) -> Self {
        let bio = record.biochemistry();
        Self {
            organism_id: record.organism_id(),
            genome_id: record.genome().id,
            brain_class,
            development_tick: bio.development.last_update_tick,
            appearance,
            mind: SavedMind { homeostasis: bio.homeostasis },
            weights: SavedWeights::default(),
            composite_genetics: None,
            lifetime_state_asset: None,
            gpu_brain: None,
        }
    }

    fn validate(&self, assets: &AssetManifest, world_seed: u64) -> Result<(), PersistenceError> {
        self.organism_id.validate()?;
        self.genome_id.validate()?;
        require_cfg(
            self.brain_class.neuron_count().is_some(),
            "creature.brain_class",
            "creature save requires canonical brain class",
        )?;
        self.appearance.validate()?;
        self.mind.homeostasis.validate_contract()?;
        if let Some(id) = &self.weights.generated_weight_asset_id {
            require_asset_reference(assets, id)?;
        }
        if let Some(r) = &self.composite_genetics {
            r.validate(assets)?;
        }
        if let Some(r) = &self.lifetime_state_asset {
            r.validate(assets)?;
        }
        if let Some(gpu_brain) = &self.gpu_brain {
            gpu_brain.validate()?;
            gpu_brain.validate_asset_manifest(assets)?;
            let expected_class = match self.brain_class {
                BrainScaleTier::Nano512 => BrainCapacityClass::N512_ID,
                BrainScaleTier::Small1024 => BrainCapacityClass::N1024_ID,
                BrainScaleTier::Standard2048 => BrainCapacityClass::N2048_ID,
                _ => {
                    return Err(cfg_err(
                        "creature.gpu_brain.capacity_class_id",
                        "GPU checkpoint requires a promoted production brain class",
                    ))
                }
            };
            require_cfg(
                gpu_brain.organism_id == self.organism_id
                    && gpu_brain.capacity_class_id == expected_class
                    && gpu_brain.tracked_objects.world_seed == world_seed,
                "creature.gpu_brain",
                "GPU checkpoint identity must match its creature record",
            )?;
        }
        Ok(())
    }
}

impl CompositeGeneticSaveRef {
    fn validate(&self, assets: &AssetManifest) -> Result<(), PersistenceError> {
        require_cfg(
            self.schema_version == 1
                && !self.creature_genome_asset_id.is_empty()
                && !self.foundation_asset_id.is_empty()
                && self.creature_genome_asset_id != self.foundation_asset_id
                && self.phenotype_hash.0 != [0; 4],
            "creature.composite_genetics",
            "composite genetic asset reference is invalid",
        )?;
        require_asset_reference(assets, &self.creature_genome_asset_id)?;
        require_asset_reference(assets, &self.foundation_asset_id)
    }
}

impl CreatureLifetimeStateSaveRef {
    fn validate(&self, assets: &AssetManifest) -> Result<(), PersistenceError> {
        require_cfg(
            self.schema_version == 1 && !self.asset_id.is_empty(),
            "creature.lifetime_state_asset",
            "lifetime-state asset reference is invalid",
        )?;
        require_asset_reference(assets, &self.asset_id)
    }
}

impl CreatureLifetimeStateAsset {
    fn validate(&self) -> Result<(), PersistenceError> {
        self.organism_id.validate()?;
        require_cfg(
            self.schema_version == 1
                && self.memory_records.len() <= 65_536
                && self.lifetime_weight_values.len() <= 1_048_576,
            "creature.lifetime_state",
            "lifetime-state asset schema or bounds are invalid",
        )?;
        let (mut mem_ids, mut syn_ids) = (BTreeSet::new(), BTreeSet::new());
        for r in &self.memory_records {
            r.memory_id.validate()?;
            r.source_organism_id.validate()?;
            require_cfg(
                r.value_q16 <= 65_535 && mem_ids.insert(r.memory_id.0),
                "creature.lifetime_state.memory_records",
                "lifetime memory identity or value is invalid",
            )?;
        }
        for w in &self.lifetime_weight_values {
            require_cfg(
                w.value.is_finite() && w.value != 0.0 && syn_ids.insert(w.synapse_index),
                "creature.lifetime_state.lifetime_weight_values",
                "lifetime weight identity or value is invalid",
            )?;
        }
        Ok(())
    }
}

fn creature_ids(creatures: &[CreatureSaveState]) -> Result<Vec<OrganismId>, PersistenceError> {
    let (mut seen, mut ids) = (BTreeSet::new(), Vec::with_capacity(creatures.len()));
    for c in creatures {
        if !c.organism_id.is_valid() {
            return Err(PersistenceError::Habitat(HabitatAuthorityError::UnknownCreature(c.organism_id)));
        }
        require_cfg(seen.insert(c.organism_id.raw()), "creatures.organism_id", "creature organism ids must be unique")?;
        ids.push(c.organism_id);
    }
    Ok(ids)
}

fn max_organism_id(objects: &[WorldObject], records: Option<&[WorldOrganismRecord]>) -> u64 {
    objects
        .iter()
        .filter(|o| o.kind == WorldObjectKind::Agent)
        .filter_map(|o| o.organism_id.map(OrganismId::raw))
        .chain(records.into_iter().flatten().map(|r| r.organism_id().raw()))
        .max()
        .unwrap_or(0)
}

type SavedOrganisms<'a> = BTreeMap<u64, &'a WorldOrganismRecord>;

impl WorldSaveState {
    fn populate_default_habitat_memberships_if_unassigned(
        &mut self,
        creatures: &[CreatureSaveState],
    ) -> Result<(), PersistenceError> {
        let ids = creature_ids(creatures)?;
        if self.habitats.is_unassigned_default() {
            for &id in &ids {
                self.habitats.register_creature(id, HabitatId::DEFAULT_WILD, Tick::ZERO)?;
            }
        }
        self.habitats.validate_at_tick(&ids, self.tick)?;
        Ok(())
    }
    fn validate_organism_records(&self) -> Result<SavedOrganisms<'_>, PersistenceError> {
        let invalid = || PersistenceError::Contract(InvalidId);
        bail_if!(self.next_organism_id <= max_organism_id(&self.objects, self.organism_records.as_deref()), invalid());
        let mut registered = BTreeMap::new();
        let Some(records) = &self.organism_records else {
            return if self.external_actor_ids.is_some() { Err(invalid()) } else { Ok(registered) };
        };
        let mut entities = BTreeSet::new();
        for r in records {
            r.validate_contract()?;
            bail_if!(
                registered.insert(r.organism_id().raw(), r).is_some() || !entities.insert(r.world_entity_id().raw()),
                invalid()
            );
        }
        entities.clear();
        let mut agents = BTreeMap::new();
        for o in &self.objects {
            bail_if!(!entities.insert(o.id.raw()), invalid());
            if o.kind == WorldObjectKind::Agent {
                let id = o.organism_id.ok_or_else(invalid)?;
                id.validate()?;
                bail_if!(agents.insert(id.raw(), o.id).is_some(), invalid());
            }
        }
        for (&id, r) in &registered {
            bail_if!(agents.remove(&id) != Some(r.world_entity_id()), invalid());
        }
        for id in self.external_actor_ids.iter().flatten() {
            id.validate()?;
            bail_if!(agents.remove(&id.raw()).is_none(), invalid());
        }
        bail_if!(
            !agents.is_empty()
                || self.habitats.memberships().iter().any(|m| !registered.contains_key(&m.organism_id.raw())),
            invalid()
        );
        Ok(registered)
    }
    fn validate(&self) -> Result<(), PersistenceError> {
        self.validate_with_terrain().map(drop)
    }
    pub(crate) fn validate_with_terrain(&self) -> Result<Option<crate::WorldTerrain>, PersistenceError> {
        let bad = || PersistenceError::Contract(InvalidId);
        require_cfg(self.seed != 0, "world.seed", "world seed must be nonzero")?;
        let terrain = crate::WorldTerrain::restore(self.terrain, self.terrain_state.as_ref())?;
        self.validate_toy_rolls()?;
        self.validate_pressure_gates(terrain.as_ref())?;
        let (mut objects, mut labels, mut seqs) = (BTreeMap::new(), BTreeSet::new(), BTreeSet::new());
        let (mut max_id, mut max_seq) = (0_u64, 0_u64);
        for o in &self.objects {
            o.validate()?;
            bail_if!(
                objects.insert(o.id.raw(), o).is_some()
                    || !labels.insert(&o.label)
                    || o.tracking_provenance.world_seed != self.seed
                    || !seqs.insert(o.tracking_provenance.spawn_sequence),
                bad()
            );
            max_id = max_id.max(o.id.raw());
            max_seq = max_seq.max(o.tracking_provenance.spawn_sequence);
        }
        bail_if!(
            self.next_entity_id <= max_id
                || (self.objects.is_empty() && self.next_entity_id == 0)
                || self.next_spawn_sequence == 0
                || self.next_spawn_sequence <= max_seq,
            bad()
        );
        self.validate_speech_clock()?;
        self.validate_speech_cooldowns()?;
        self.validate_last_player_gift()?;
        for touched in &self.last_touched_entities {
            touched.validate()?;
            bail_if!(!objects.contains_key(&touched.raw()), bad());
        }
        for u in &self.audible_utterances {
            u.validate_contract()?;
            bail_if!(
                u.emitted_tick.raw() > self.tick.raw() || u.expires_after_tick.raw() < self.tick.raw(),
                ContractError::InvalidPerceptionFrame.into()
            );
        }
        self.ecology.validate()?;
        for c in &self.ecology.autonomous_critters {
            bail_if!(
                c.last_tick.raw() > self.tick.raw()
                    || !objects
                        .get(&c.object_id.raw())
                        .is_some_and(|o| o.kind == WorldObjectKind::Food && o.organism_id.is_none()),
                bad()
            );
        }
        if let Some(vb) = &self.voxel_backend {
            require_cfg(
                vb.world_seed == self.seed,
                "world.voxel_backend.world_seed",
                "voxel backend seed must match world seed",
            )?;
            vb.validate().map_err(PersistenceError::Contract)?;
        }
        bail_if!(self.ecology.resources.iter().any(|r| !objects.contains_key(&r.object_id.raw())), bad());
        let records = self.validate_organism_records()?;
        for (id, obs) in &self.ingestion_observations {
            obs.validate_at(self.tick)?;
            bail_if!(
                !self
                    .objects
                    .iter()
                    .any(|o| o.kind == WorldObjectKind::Agent && o.organism_id == Some(OrganismId(*id)))
                    || records.get(id).is_some_and(|r| !r.lifecycle().is_alive()),
                bad()
            );
        }
        let has_records = self.organism_records.is_some();
        let external: BTreeSet<u64> = self
            .objects
            .iter()
            .filter(|o| o.kind == WorldObjectKind::Agent)
            .filter_map(|o| o.organism_id.map(OrganismId::raw))
            .filter(|id| !records.contains_key(id))
            .collect();
        self.validate_interactions(|id| {
            has_records && id > 0 && id < self.next_organism_id && !external.contains(&id)
        })?;
        let habitat_creatures: Vec<_> = self.habitats.memberships().iter().map(|m| m.organism_id).collect();
        self.habitats.validate_at_tick(&habitat_creatures, self.tick)?;
        Ok(terrain)
    }
    pub(crate) fn validate_last_player_gift(&self) -> ContractResult<()> {
        let Some(id) = self.last_player_gift else { return Ok(()) };
        id.validate()?;
        bail_if!(id.raw() >= self.next_entity_id, InvalidId);
        if let Some(o) = self.objects.iter().find(|o| o.id == id) {
            bail_if!(!matches!(o.kind, WorldObjectKind::Food | WorldObjectKind::Ball), InvalidId);
        } else if let Some(stored) =
            self.island_life.as_ref().and_then(|l| l.dressing.as_ref()).and_then(|d| d.satchel.get(&id.raw()))
        {
            bail_if!(
                stored.object.id != id || !matches!(stored.object.kind, WorldObjectKind::Food | WorldObjectKind::Ball),
                InvalidId
            );
        }
        Ok(())
    }
    pub(crate) fn validate_speech_clock(&self) -> ContractResult<()> {
        let max_id = self.audible_utterances.iter().map(|u| u.utterance_id.raw()).max().unwrap_or(0);
        alife_core::reject_if(self.next_utterance_id == 0 || self.next_utterance_id <= max_id, InvalidId)
    }
    pub(crate) fn validate_speech_cooldowns(&self) -> ContractResult<()> {
        let mut last_spoken = BTreeMap::new();
        for (organism, tick) in &self.last_creature_utterance_ticks {
            organism.validate()?;
            bail_if!(
                tick.raw() > self.tick.raw() || last_spoken.insert(organism.raw(), tick.raw()).is_some(),
                InvalidId
            );
        }
        let mut replies = BTreeSet::new();
        for &(speaker, tick) in &self.last_peer_reply_ticks {
            bail_if!(
                last_spoken.get(&speaker.raw()).is_none_or(|&last| tick.raw() > last) || !replies.insert(speaker.raw()),
                InvalidId
            );
        }
        if self.delivered_utterance_ticks.is_empty() {
            return Ok(());
        }
        let messages: BTreeMap<_, _> = self.audible_utterances.iter().map(|u| (u.utterance_id, u)).collect();
        let listeners: BTreeSet<_> = self.objects.iter().filter_map(|o| o.organism_id.map(OrganismId::raw)).collect();
        let mut seen = BTreeSet::new();
        for &(listener, id, heard) in &self.delivered_utterance_ticks {
            let u = messages.get(&id).ok_or(InvalidId)?;
            bail_if!(
                !listeners.contains(&listener.raw())
                    || !seen.insert((listener.raw(), id))
                    || u.speaker_id == Some(listener)
                    || u.addressee.is_some_and(|to| to != listener)
                    || heard.raw() < u.emitted_tick.raw()
                    || heard.raw() > self.tick.raw(),
                ContractError::InvalidPerceptionFrame
            );
        }
        Ok(())
    }
    pub(crate) fn validate_interactions(&self, is_alive: impl Fn(u64) -> bool) -> ContractResult<()> {
        for (&actor, push) in &self.peer_pushes {
            push.validate(actor, self.tick)?;
        }
        for (id, e) in &self.pending_player_care {
            e.validate_contract()?;
            bail_if!(
                !is_alive(*id)
                    || (e.damage != 0.0 && e.damage != 0.02)
                    || [
                        e.energy,
                        e.temperature_stress,
                        e.nutrition,
                        e.ingested_repair_v1,
                        e.play_stimulation,
                        e.perceived_novelty,
                        e.investigation,
                        e.sleep_recovery,
                        e.mating_opportunity,
                        e.mate_scent,
                    ]
                    .into_iter()
                    .any(|v| v != 0.0),
                InvalidId,
            );
        }
        Ok(())
    }
    fn restore(&self) -> Result<HeadlessWorld, PersistenceError> {
        HeadlessWorld::from_portable_world(self)
    }
}

impl WorldObject {
    pub(crate) fn validate(&self) -> Result<(), PersistenceError> {
        bail_if!(
            self.schema_version != WORLD_OBJECT_SAVE_SCHEMA_VERSION,
            PersistenceError::SchemaVersion {
                schema: "alife.world_object.v2",
                expected: WORLD_OBJECT_SAVE_SCHEMA_VERSION,
                actual: self.schema_version,
            }
        );
        self.validate_contract()?;
        Ok(())
    }
    pub(crate) fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.schema_version != WORLD_OBJECT_SAVE_SCHEMA_VERSION || self.label.is_empty(), InvalidId);
        self.id.validate()?;
        crate::headless::food_consequences::validate_food_repair(self.kind, self.ingested_repair_v1)?;
        if let Some(id) = self.organism_id {
            id.validate()?;
        }
        if let Some(id) = self.carried_by {
            id.validate()?;
        }
        bail_if!(self.activity_hold && (self.carried_by.is_none() || self.consumed), InvalidId);
        if let Some(state) = self.local_steering {
            state.validate()?;
            bail_if!(self.kind != WorldObjectKind::Agent, InvalidId);
        }
        self.position.validate()?;
        bail_if!(
            !self.body_yaw.is_finite()
                || !self.head_yaw.is_finite()
                || self.head_yaw.abs() > 70.0_f32.to_radians()
                || !self.optical_opacity.is_finite()
                || !(0.0..=1.0).contains(&self.optical_opacity),
            ContractError::ScalarOutOfRange
        );
        self.grounded_physical.validate_contract()?;
        if let Some(panel) = self.inspection_panel {
            panel.validate(self.kind, self.grounded_physical.material)?;
        }
        self.tracking_provenance.validate_contract()?;
        bail_if!(self.tracking_key != self.tracking_provenance.canonical_key(), InvalidId);
        bail_if!(
            [self.radius, self.nutrition, self.hazard_pain, self.social_affinity].into_iter().any(|v| !v.is_finite()),
            ContractError::NonFiniteFloat
        );
        alife_core::reject_if(
            self.radius <= 0.0
                || !(0.0..=1.0).contains(&self.nutrition)
                || !(0.0..=1.0).contains(&self.hazard_pain)
                || !(-1.0..=1.0).contains(&self.social_affinity),
            ContractError::ScalarOutOfRange,
        )
    }
}

fn require_asset_reference(assets: &AssetManifest, asset_id: &str) -> Result<(), PersistenceError> {
    if assets.contains_asset(asset_id) {
        Ok(())
    } else {
        Err(PersistenceError::MissingAssetReference { asset_id: asset_id.into() })
    }
}
fn require_named_schema(
    actual_schema: &str,
    expected_schema: &'static str,
    actual_version: u16,
    expected_version: u16,
) -> Result<(), PersistenceError> {
    bail_if!(
        actual_schema != expected_schema,
        PersistenceError::Schema { expected: expected_schema, actual: actual_schema.into() }
    );
    bail_if!(
        actual_version != expected_version,
        PersistenceError::SchemaVersion { schema: expected_schema, expected: expected_version, actual: actual_version }
    );
    Ok(())
}
fn peek_schema(text: &str, expected_schema: &'static str, expected_version: u16) -> Result<(), PersistenceError> {
    let value: serde_json::Value = serde_json::from_str(text)?;
    let actual_schema = value.get("schema").and_then(serde_json::Value::as_str).unwrap_or_default();
    let actual_version = value
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or_default();
    require_named_schema(actual_schema, expected_schema, actual_version, expected_version)
}
fn validate_relative_path(asset_id: &str, path: &Path) -> Result<(), PersistenceError> {
    bail_if!(
        path.as_os_str().is_empty() || path.is_absolute(),
        manifest_err(asset_id, "path must be non-empty and relative")
    );
    bail_if!(
        path.components().any(|c| !matches!(c, Component::Normal(_))),
        manifest_err(asset_id, "path may not contain parent/current/root prefixes")
    );
    Ok(())
}

#[cfg(test)]
mod terrain_persistence_tests {
    use super::*;
    use alife_core::Vec3f;
    #[test]
    fn custom_terrain_save_reloads_geometry_limits_and_signature() {
        let data = crate::TerrainData {
            width: 2,
            depth: 2,
            origin_x: 1000.0,
            origin_z: 2000.0,
            spacing: 10.0,
            heights: vec![7.0, 8.0, 7.0, 8.0],
            obstacles: vec![[1005.0, 2000.0, 1005.1, 2010.0, 7.0, 10.0]],
            water_level: Some(3.0),
        };
        let limits = crate::LocomotionLimits { body_radius: 0.4, ..Default::default() };
        let mut world =
            crate::HeadlessScenarioBuilder::new(71).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        world
            .enable_terrain_for_new_game(
                crate::WorldTerrain::new(data.clone(), limits).unwrap(),
                Vec3f::new(1001.0, 0.0, 2001.0),
            )
            .unwrap();
        world = HeadlessWorld::from_save_state(&world.save_state()).unwrap();
        let mut decoded: WorldSaveState =
            serde_json::from_slice(&serde_json::to_vec(&world.save_state()).unwrap()).unwrap();
        let mut restored = decoded.restore().unwrap();
        assert_eq!(restored.terrain_binding(), world.terrain_binding());
        assert_eq!(restored.save_state(), HeadlessWorld::from_save_state(&decoded).unwrap().save_state());
        assert_eq!(
            (restored.terrain().unwrap().surface().data(), restored.terrain().unwrap().limits()),
            (data, limits)
        );
        assert_eq!(restored.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
        let command = alife_core::ActionCommand::structured(
            OrganismId(1),
            alife_core::ActionKind::Move.canonical_id(),
            alife_core::ActionKind::Move,
            alife_core::ActionTarget::new(None, Some(Vec3f::new(1001.3, 7.13, 2001.0))),
            alife_core::Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            alife_core::Confidence::new(0.9).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(world.apply_command(&command).unwrap(), restored.apply_command(&command).unwrap());
        assert_eq!(
            world.entity(world.entity_id("walker").unwrap()).unwrap().position,
            restored.entity(restored.entity_id("walker").unwrap()).unwrap().position
        );
        assert!(restored
            .terrain()
            .unwrap()
            .resolve_move(Vec3f::new(1004.0, 7.4, 2001.0), Vec3f::new(1006.0, 0.0, 2001.0))
            .is_none());
        decoded.terrain_state.as_mut().unwrap().data.heights[0] += 1.0;
        assert!(decoded.restore().is_err());
        decoded.terrain = None;
        assert!(decoded.restore().is_err());
    }
    #[test]
    fn player_carry_save_roundtrip_validates_the_release_surface() {
        let mut world =
            crate::HeadlessScenarioBuilder::new(93026).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        world.enable_terrain_for_new_game(crate::island_terrain(), Vec3f::new(80.0, 0.0, 250.0)).unwrap();
        let id = world.entity_id("walker").unwrap();
        let original = world.entity(id).unwrap().position;
        world.begin_player_hold(id).unwrap();
        let mut decoded: WorldSaveState =
            serde_json::from_slice(&serde_json::to_vec(&world.save_state()).unwrap()).unwrap();
        let mut restored = decoded.restore().unwrap();
        assert_eq!(restored.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
        restored.release_player_hold().unwrap();
        assert_eq!(restored.entity(id).unwrap().position, original);
        decoded.player_hold.as_mut().unwrap().last_ground.y += 1.0;
        assert!(decoded.restore().is_err());
        decoded.player_hold.as_mut().unwrap().last_ground = Vec3f::new(-500.0, 0.0, -600.0);
        assert!(decoded.restore().is_err());
        let mut legacy = serde_json::to_value(restored.save_state()).unwrap();
        legacy.as_object_mut().unwrap().remove("player_hold");
        let legacy: WorldSaveState = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy.restore().unwrap().player_held_object(), None);
    }
}

#[cfg(test)]
mod manifest_validation_tests {
    use super::*;

    fn write_entry(root: &Path, id: &str, rel: &str, body: &[u8]) -> AssetManifestEntry {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, body).unwrap();
        AssetManifestEntry {
            asset_id: id.into(),
            kind: AssetKind::Other,
            relative_path: rel.into(),
            digest: PortableAssetDigest::for_file(&path).unwrap(),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(body.len() as u64),
            provenance: None,
        }
    }

    #[test]
    fn parallel_manifest_validation_preserves_exact_error_and_duplicate_precedence() {
        let dir = alife_storage::TemporaryDirectory::new().unwrap();
        let root = dir.path();
        let mut manifest = AssetManifest::empty();
        for i in 0..16 {
            let body = format!("{{\"index\":{i}}}\n");
            manifest.entries.push(write_entry(
                root,
                &format!("asset-{i:02}"),
                &format!("bank/item-{i:02}.json"),
                body.as_bytes(),
            ));
        }
        manifest.entries.push(AssetManifestEntry {
            asset_id: "optional-absent".into(),
            kind: AssetKind::Other,
            relative_path: "bank/optional-missing.json".into(),
            digest: PortableAssetDigest::for_bytes(b"{}"),
            presence: AssetPresence::Optional,
            schema_version: 1,
            size_bytes: Some(2),
            provenance: None,
        });
        manifest.validate_with_root(root).unwrap();
        manifest.validate_entries_parallel(root, 4).unwrap();

        let mut dup_before_missing = manifest.clone();
        dup_before_missing.entries[3].asset_id = dup_before_missing.entries[1].asset_id.clone();
        dup_before_missing.entries[12].relative_path = "bank/does-not-exist.json".into();
        assert!(matches!(
            dup_before_missing.validate_entries_parallel(root, 4),
            Err(PersistenceError::InvalidAssetManifest { ref asset_id, message: "duplicate asset id" }) if asset_id == "asset-01"
        ));

        let mut digest_before_dup = manifest.clone();
        digest_before_dup.entries[2].digest = PortableAssetDigest::for_bytes(b"different");
        digest_before_dup.entries[6].asset_id = digest_before_dup.entries[0].asset_id.clone();
        digest_before_dup.entries[10].relative_path = "bank/missing.json".into();
        assert!(matches!(
            digest_before_dup.validate_entries_parallel(root, 4),
            Err(PersistenceError::DigestMismatch { ref asset_id, .. }) if asset_id == "asset-02"
        ));

        let mut same_idx = manifest.clone();
        same_idx.entries[3].asset_id = same_idx.entries[1].asset_id.clone();
        same_idx.entries[3].relative_path = "bank/same-index-missing.json".into();
        assert!(matches!(
            same_idx.validate_entries_parallel(root, 4),
            Err(PersistenceError::MissingRequiredAsset { ref asset_id, .. }) if asset_id == "asset-01"
        ));

        let mut required_missing = manifest;
        required_missing.entries[11].relative_path = "bank/missing-required.json".into();
        assert!(matches!(
            required_missing.validate_entries_parallel(root, 4),
            Err(PersistenceError::MissingRequiredAsset { ref asset_id, .. }) if asset_id == "asset-11"
        ));
    }
}
