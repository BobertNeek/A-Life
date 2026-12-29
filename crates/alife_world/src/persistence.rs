//! Portable saves, runtime configuration, and asset manifests.
//!
//! These portable records intentionally store stable IDs, summaries, and asset
//! references. Engine-local handles and bulk tensors stay outside save files.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

use alife_core::{
    require_complete_v3_organism_state, require_version, ArchitectureMigrationError, BodyEventDelta,
    BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationWeightAsset, GenomeId, HomeostaticSnapshot, MemoryId,
    OrganismId, PhenotypeCompiler, PhenotypeHash, PolicyBackend, ScaffoldContractError, SchemaKind, SchemaVersions,
    SensorProfile, TeacherPerceptionChannel, Tick, UtteranceId, Validate, Vec3f, WorldEntityId,
    PACKED_EXPERIENCE_SCHEMA_VERSION,
};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::{
    appearance::CreatureAppearanceGenome,
    ecology::EcologyState,
    grounded_sensing::GroundedPhysicalProperties,
    habitat::{HabitatAuthority, HabitatAuthorityError, HabitatId},
    headless::{HeadlessWorld, WorldObject, WorldObjectKind},
    organism::WorldOrganismRecord,
    persistent_voxel::{migrated_voxel_backend_for_world, PersistentVoxelProfileId, PersistentVoxelWorldSaveState},
    tracked_objects::{PhysicalTrackingKey, PhysicalTrackingProvenance, PHYSICAL_TRACKING_PROVENANCE_SCHEMA_VERSION},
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
    Contract(#[from] ScaffoldContractError),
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
    #[error("genetic fixed layer cannot be mutable in default portable saves")]
    GeneticLayerMutable,
    #[error("migration from {from_schema_version} to {to_schema_version} is not implemented")]
    MigrationUnsupported { from_schema_version: u16, to_schema_version: u16 },
    #[error("architecture migration failed: {0}")]
    ArchitectureMigration(#[from] ArchitectureMigrationError),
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
        Self::for_open_file(path, fs::File::open(path)?)
    }

    fn for_open_file(path: &Path, file: fs::File) -> Result<Self, PersistenceError> {
        use std::io::{BufRead, BufReader};
        let mut hash = Fnv1aWriter::new();
        // Checkpoints contain many multi-megabyte, LF-only JSON banks. Read
        // them in larger blocks and normalize only where a CR can occur.
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        if is_portable_text_asset(path) {
            // A CR at the buffer boundary belongs to a possible CRLF pair.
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
        let Some(hex) = self.0.strip_prefix("fnv1a64:") else {
            return Err(PersistenceError::InvalidAssetManifest {
                asset_id: "<digest>".to_string(),
                message: "digest must use fnv1a64:<16-hex> format",
            });
        };
        if hex.len() == 16 && hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
            Ok(())
        } else {
            Err(PersistenceError::InvalidAssetManifest {
                asset_id: "<digest>".to_string(),
                message: "digest must use fnv1a64:<16-hex> format",
            })
        }
    }
}

fn is_portable_text_asset(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|extension| extension.to_str()).map(str::to_ascii_lowercase).as_deref(),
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
            schema: P34_ASSET_MANIFEST_SCHEMA.to_string(),
            schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        let text = fs::read_to_string(path)?;
        peek_schema(&text, P34_ASSET_MANIFEST_SCHEMA, P34_ASSET_MANIFEST_SCHEMA_VERSION)?;
        let manifest: Self = serde_json::from_str(&text)?;
        Ok(manifest)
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
            if !ids.insert(entry.asset_id.as_str()) {
                return Err(PersistenceError::InvalidAssetManifest {
                    asset_id: entry.asset_id.clone(),
                    message: "duplicate asset id",
                });
            }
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
                if !ids.insert(entry.asset_id.as_str()) {
                    return Err(PersistenceError::InvalidAssetManifest {
                        asset_id: entry.asset_id.clone(),
                        message: "duplicate asset id",
                    });
                }
            }
            return Ok(());
        }
        self.validate_entries_parallel(root, workers)
    }
    fn validate_entries_parallel(&self, root: &Path, workers: usize) -> Result<(), PersistenceError> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let entries = &self.entries;
        let next_index = AtomicUsize::new(0);
        let earliest_err = AtomicUsize::new(entries.len());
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
            let mut handles = Vec::with_capacity(workers.saturating_sub(1));
            for _ in 0..workers.saturating_sub(1) {
                handles.push(scope.spawn(worker_body));
            }
            let mut best = worker_body();
            for handle in handles {
                if let Some((idx, err)) = handle.join().expect("asset manifest validation worker panicked") {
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
            if !ids.insert(entry.asset_id.as_str()) {
                return Err(PersistenceError::InvalidAssetManifest {
                    asset_id: entry.asset_id.clone(),
                    message: "duplicate asset id",
                });
            }
        }
        if let Some((_, err)) = first_err {
            return Err(err);
        }
        Ok(())
    }
    pub fn contains_asset(&self, asset_id: &str) -> bool {
        self.entries.iter().any(|entry| entry.asset_id == asset_id)
    }
    fn entry(&self, asset_id: &str) -> Result<&AssetManifestEntry, PersistenceError> {
        self.entries
            .iter()
            .find(|entry| entry.asset_id == asset_id)
            .ok_or_else(|| PersistenceError::MissingAssetReference { asset_id: asset_id.to_string() })
    }
}

impl AssetManifestEntry {
    fn validate_in_memory(&self) -> Result<(), PersistenceError> {
        if self.asset_id.is_empty() || self.schema_version == 0 {
            return Err(PersistenceError::InvalidAssetManifest {
                asset_id: self.asset_id.clone(),
                message: "asset id and schema version are required",
            });
        }
        self.digest.validate_format()?;
        let relative = Path::new(&self.relative_path);
        validate_relative_path(&self.asset_id, relative)?;
        Ok(())
    }
    fn validate(&self, root: &Path) -> Result<(), PersistenceError> {
        self.validate_in_memory()?;
        let relative = Path::new(&self.relative_path);
        let path = root.join(relative);
        // Size and contents must come from the same open file. Only a missing
        // file permits an optional entry to skip validation.
        let file = match fs::File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return match self.presence {
                    AssetPresence::Required => {
                        Err(PersistenceError::MissingRequiredAsset { asset_id: self.asset_id.clone(), path })
                    }
                    AssetPresence::Optional => Ok(()),
                };
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(expected_size) = self.size_bytes {
            if file.metadata()?.len() != expected_size {
                return Err(PersistenceError::InvalidAssetManifest {
                    asset_id: self.asset_id.clone(),
                    message: "asset size metadata does not match file",
                });
            }
        }
        let actual = PortableAssetDigest::for_open_file(&path, file)?;
        if actual != self.digest {
            return Err(PersistenceError::DigestMismatch {
                asset_id: self.asset_id.clone(),
                expected: self.digest.0.clone(),
                actual: actual.0,
            });
        }
        Ok(())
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
    if phenotype_hash.0 == [0; 4] {
        return Err(PersistenceError::InvalidConfig {
            field: "composite_genetics.phenotype_hash",
            message: "phenotype hash must be nonzero",
        });
    }
    let genome_bytes = serde_json::to_vec_pretty(creature_genome)?;
    let foundation_bytes = foundation.encode_canonical()?;
    let genome_entry = persist_content_addressed_asset(
        root.as_ref(),
        AssetKind::CompositeGenome,
        "composite-genomes",
        "json",
        &genome_bytes,
        "authoritative composite CreatureGenome",
    )?;
    let foundation_entry = persist_content_addressed_asset(
        root.as_ref(),
        AssetKind::FoundationWeights,
        "foundations",
        "alife-foundation",
        &foundation_bytes,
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
        || inherited.is_some_and(|asset| asset.manifest().sensor_profile().uses_gaze_motion())
    {
        if inherited != Some(foundation) {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.composite_genetics",
                message: "motion birth requires its exact inherited foundation",
            });
        }
        return Ok(SensorProfile::GroundedTerrainMotionV3);
    }
    // The original composite format implicitly selected object slots.
    Ok(SensorProfile::GroundedObjectSlotsV1)
}

pub fn persist_creature_lifetime_state_asset(
    root: impl AsRef<Path>,
    state: &CreatureLifetimeStateAsset,
) -> Result<(CreatureLifetimeStateSaveRef, AssetManifestEntry), PersistenceError> {
    state.validate()?;
    let bytes = serde_json::to_vec_pretty(state)?;
    let entry = persist_content_addressed_asset(
        root.as_ref(),
        AssetKind::LifetimeState,
        "lifetime-state",
        "json",
        &bytes,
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
    if bytes.is_empty() {
        return Err(PersistenceError::InvalidAssetManifest {
            asset_id: directory.to_string(),
            message: "content-addressed asset cannot be empty",
        });
    }
    let digest = PortableAssetDigest::for_bytes(bytes);
    let digest_suffix = digest.0.strip_prefix("fnv1a64:").ok_or(PersistenceError::InvalidAssetManifest {
        asset_id: directory.to_string(),
        message: "content-addressed asset digest is malformed",
    })?;
    let relative_path = format!("assets/{directory}/{digest_suffix}.{extension}");
    let path = root.join(&relative_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if path.exists() {
        if fs::read(&path)? != bytes {
            return Err(PersistenceError::DigestMismatch {
                asset_id: format!("{directory}-{digest_suffix}"),
                expected: digest.0.clone(),
                actual: PortableAssetDigest::for_file(&path)?.0,
            });
        }
    } else {
        alife_storage::write(&path, bytes)?;
    }
    Ok(AssetManifestEntry {
        asset_id: format!("{directory}-{digest_suffix}"),
        kind,
        relative_path,
        digest,
        presence: AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(bytes.len() as u64),
        provenance: Some(provenance.to_string()),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainPolicyConfig {
    pub schema_version: u16,
    pub policy: PolicyBackend,
}

impl BrainPolicyConfig {
    /// Explicit offline mode. Version 1 remains the unchanged gameplay contract.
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
        let backend_state_valid = self.requested_backend_mode == "GpuAuthoritative"
            && if self.authority.authoritative {
                self.selected_backend_mode == "GpuAuthoritative" && self.unavailable_reason.is_none()
            } else {
                self.selected_backend_mode == "Unavailable"
                    && self.unavailable_reason.as_deref().is_some_and(|reason| !reason.trim().is_empty())
            };
        if self.requested_backend_mode.trim().is_empty()
            || self.selected_backend_mode.trim().is_empty()
            || self.validation_profile.trim().is_empty()
            || self.selected_scale_profile.trim().is_empty()
            || self.class_bucket_allocations.is_empty()
            || self.shader_abi_versions.shader_manifest.is_empty()
            || self.shader_abi_versions.abi_manifest.is_empty()
            || self.last_safe_checkpoint.save_id.trim().is_empty()
            || self.last_safe_checkpoint.checkpoint_label.trim().is_empty()
            || !self.last_safe_checkpoint.sealed_patch_boundary
            || !backend_state_valid
            || !self.authority.failure_stops_learned_actions
            || !self.no_active_bulk_readback
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime",
                message: "GPU runtime descriptor is incomplete",
            });
        }
        if self.authority.authoritative
            && (self.adapter_identity.adapter_name.as_deref().is_none_or(str::is_empty)
                || self.adapter_identity.backend_api.as_deref().is_none_or(str::is_empty))
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime.adapter_identity",
                message: "selected GPU backend requires adapter name and API",
            });
        }
        self.brain_residency_slots.validate()?;
        self.active_profile_caps.validate()?;
        for allocation in &self.class_bucket_allocations {
            allocation.validate()?;
        }
        if self.compact_action_readback_bytes_per_creature == 0
            || self.compact_action_readback_bytes_per_creature
                > self.active_profile_caps.staging_readback_budget_kib.saturating_mul(1024)
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime.compact_action_readback_bytes_per_creature",
                message: "compact action readback budget must be bounded and nonzero",
            });
        }
        Ok(())
    }
}

impl GpuRuntimeResidencySlots {
    fn validate(&self) -> Result<(), PersistenceError> {
        if self.hot_slots == 0
            || self.warm_slots == 0
            || self.hot_slots.saturating_add(self.warm_slots).saturating_add(self.cold_slots) == 0
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime.brain_residency_slots",
                message: "runtime residency slots must include hot and warm brains",
            });
        }
        Ok(())
    }
}

impl GpuRuntimeClassBucketAllocation {
    fn validate(&self) -> Result<(), PersistenceError> {
        if self.brain_class.neuron_count().is_none()
            || self.max_creatures == 0
            || self.hot_slots.saturating_add(self.warm_slots) == 0
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime.class_bucket_allocations",
                message: "class buckets require a canonical brain class and active slots",
            });
        }
        Ok(())
    }
}

impl GpuRuntimeActiveProfileCaps {
    fn validate(&self) -> Result<(), PersistenceError> {
        for value in [self.target_frame_ms, self.renderer_reserve_ms, self.gpu_neural_budget_ms] {
            if !value.is_finite() || value <= 0.0 {
                return Err(PersistenceError::InvalidConfig {
                    field: "gpu_runtime.active_profile_caps",
                    message: "profile timing caps must be finite and positive",
                });
            }
        }
        if self.target_fps == 0
            || self.neural_heap_mb == 0
            || self.staging_readback_budget_kib == 0
            || self.chunk_activation_radius == 0
            || self.active_chunk_cap == 0
            || self.vfx_budget.trim().is_empty()
            || self.adaptive_throttling_order.is_empty()
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime.active_profile_caps",
                message: "profile caps must record frame, heap, chunk, staging, and throttle budgets",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoggingConfig {
    pub enabled: bool,
    pub packed_log_schema_version: u16,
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
            schema: P34_RUNTIME_CONFIG_SCHEMA.to_string(),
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
            logging: LoggingConfig {
                enabled: true,
                packed_log_schema_version: PACKED_EXPERIENCE_SCHEMA_VERSION,
                max_side_buffer_bytes: 4 * 1024 * 1024,
                relative_log_path: None,
            },
            asset_root: "assets".to_string(),
            save_root: "saves".to_string(),
        }
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        let text = fs::read_to_string(path)?;
        peek_schema(&text, P34_RUNTIME_CONFIG_SCHEMA, P34_RUNTIME_CONFIG_SCHEMA_VERSION)?;
        let config: Self = serde_json::from_str(&text)?;
        Ok(config)
    }
    pub fn validate(&self) -> Result<(), PersistenceError> {
        require_named_schema(
            &self.schema,
            P34_RUNTIME_CONFIG_SCHEMA,
            self.schema_version,
            P34_RUNTIME_CONFIG_SCHEMA_VERSION,
        )?;
        if self.deterministic_seed == 0 {
            return Err(PersistenceError::InvalidConfig {
                field: "deterministic_seed",
                message: "seed must be nonzero for reproducible saves",
            });
        }
        if self.brain_class.neuron_count().is_none() {
            return Err(PersistenceError::InvalidConfig {
                field: "brain_class",
                message: "portable default config requires a canonical brain class",
            });
        }
        if self.benchmark_population_tier == 0 {
            return Err(PersistenceError::InvalidConfig {
                field: "benchmark_population_tier",
                message: "benchmark tier population must be nonzero",
            });
        }
        self.brain_policy.validate()?;
        if self.brain_policy.policy == PolicyBackend::NeuralClosedLoopCpu && self.features.gpu_backend_enabled {
            return Err(PersistenceError::InvalidConfig {
                field: "brain_policy",
                message: "offline CPU execution cannot request a GPU backend",
            });
        }
        if self.features.offline_tools_required {
            return Err(PersistenceError::InvalidConfig {
                field: "features.offline_tools_required",
                message: "offline tools cannot be runtime prerequisites",
            });
        }
        if self.school.teacher_enabled && !self.features.school_enabled {
            return Err(PersistenceError::InvalidConfig {
                field: "school.teacher_enabled",
                message: "teacher requires school feature flag",
            });
        }
        if self.school.save_teacher_private_state {
            return Err(PersistenceError::InvalidConfig {
                field: "school.save_teacher_private_state",
                message: "teacher-private state is not part of portable saves",
            });
        }
        if self.semantic.required && self.semantic.provider.is_none() {
            return Err(PersistenceError::InvalidConfig {
                field: "semantic.provider",
                message: "required semantic provider must be named",
            });
        }
        if self.gpu_limits.max_storage_buffers == 0
            || !self.gpu_limits.neural_budget_ms.is_finite()
            || self.gpu_limits.neural_budget_ms <= 0.0
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_limits",
                message: "GPU limits must be finite and positive",
            });
        }
        if !self.gpu_limits.no_active_gameplay_readback {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_limits.no_active_gameplay_readback",
                message: "portable configs must preserve no-readback policy",
            });
        }
        require_version(
            SchemaKind::PackedLog,
            PACKED_EXPERIENCE_SCHEMA_VERSION,
            self.logging.packed_log_schema_version,
        )?;
        if self.logging.max_side_buffer_bytes == 0 {
            return Err(PersistenceError::InvalidConfig {
                field: "logging.max_side_buffer_bytes",
                message: "side buffer cap must be nonzero",
            });
        }
        if let Some(path) = &self.logging.relative_log_path {
            validate_relative_path("logging.relative_log_path", Path::new(path))?;
        }
        validate_relative_path("asset_root", Path::new(&self.asset_root))?;
        validate_relative_path("save_root", Path::new(&self.save_root))?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureMindSaveSummary {
    pub tick: Tick,
    pub homeostasis: HomeostaticSnapshot,
    pub memory_record_count: u32,
    pub memory_source_ids: Vec<alife_core::MemoryId>,
    pub concept_count: u32,
    pub edge_count: u32,
    pub simplex_count: u32,
    pub unresolved_gap_count: u32,
    pub sleep_state_label: String,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightLayerSaveSummary {
    pub generated_weight_asset_id: Option<String>,
    pub genetic_fixed_digest: String,
    pub genetic_layer_mutable: bool,
    pub lifetime_consolidated_entries: u32,
    pub h_operational_entries: u32,
    pub h_shadow_entries: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearningTraceSaveSummary {
    pub lifetime_learning_enabled: bool,
    pub lamarckian_mode_enabled: bool,
    pub last_consolidated_tick: Option<Tick>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureSaveState {
    pub organism_id: OrganismId,
    pub genome_id: GenomeId,
    pub brain_class: BrainScaleTier,
    pub development_tick: Tick,
    #[serde(default)]
    pub appearance: CreatureAppearanceGenome,
    pub mind: CreatureMindSaveSummary,
    pub weights: WeightLayerSaveSummary,
    pub learning: LearningTraceSaveSummary,
    #[serde(default)]
    pub composite_genetics: Option<CompositeGeneticSaveRef>,
    #[serde(default)]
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchoolSaveState {
    pub schema_version: u16,
    pub enabled: bool,
    pub active_curriculum_id: Option<String>,
    pub teacher_private_state_saved: bool,
}

impl Default for SchoolSaveState {
    fn default() -> Self {
        Self {
            schema_version: SchemaVersions::CURRENT.teacher_school.raw(),
            enabled: false,
            active_curriculum_id: None,
            teacher_private_state_saved: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterRemapEntry {
    pub stable_world_entity_id: WorldEntityId,
    pub adapter_namespace: String,
    pub adapter_slot: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterRemapTable {
    pub entries: Vec<AdapterRemapEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WorldObjectSaveState {
    pub schema_version: u16,
    pub id: WorldEntityId,
    pub label: String,
    pub kind: WorldObjectKind,
    pub organism_id: Option<OrganismId>,
    pub position: Vec3f,
    pub body_yaw: f32,
    pub head_yaw: f32,
    pub optical_opacity: f32,
    pub radius: f32,
    pub nutrition: f32,
    pub hazard_pain: f32,
    #[serde(default, skip_serializing_if = "food_repair_is_zero")]
    pub ingested_repair_v1: f32,
    pub token_id: Option<u32>,
    pub social_affinity: f32,
    pub teacher_channel: Option<TeacherPerceptionChannel>,
    pub consumed: bool,
    pub carried_by: Option<OrganismId>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub activity_hold: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_steering: Option<crate::LocalSteeringState>,
    pub grounded_physical: GroundedPhysicalProperties,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspection_panel: Option<crate::InspectionPanel>,
    pub tracking_provenance: PhysicalTrackingProvenance,
    pub tracking_key: PhysicalTrackingKey,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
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
    pub objects: Vec<WorldObjectSaveState>,
    pub last_touched_entities: Vec<WorldEntityId>,
    #[serde(default)]
    pub audible_utterances: Vec<AudibleUtterance>,
    #[serde(default)]
    pub last_creature_utterance_ticks: Vec<(OrganismId, Tick)>,
    /// A live sound can still reach other listeners after a save. Preserve
    /// who already heard it so the same listener gets no second exposure.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delivered_utterance_ticks: Vec<(OrganismId, UtteranceId, Tick)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub last_peer_reply_ticks: Vec<(OrganismId, Tick)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub peer_pushes: BTreeMap<u64, crate::PeerPush>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pending_player_care: BTreeMap<u64, BodyEventDelta>,
    /// Last applied player-care receipt per organism. History, not a pending
    /// obligation: older saves predate it and load with an empty map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub last_player_care: BTreeMap<u64, crate::PlayerCareReceipt>,
    /// Last familiarity record per organism. History, not a pending
    /// obligation: older saves predate it and load with an empty map,
    /// which reads as unknown, never as hostile or trusting.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub last_familiarity: BTreeMap<u64, crate::PlayerFamiliarity>,
    /// Learned peer-to-peer kin/rival scent familiarity. Empty in older saves
    /// and in worlds without `kin_scent` loci.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_scent_familiarity: Vec<crate::PeerScentFamiliarityRecord>,
    /// Older saves predate post-ingestion sensory continuity and have no sample.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ingestion_observations: BTreeMap<u64, crate::IngestionObservation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_hold: Option<crate::headless::player_hand::PlayerHold>,
    /// Exact last physical gift placed, harvested, or offered by the player.
    /// Older saves predate it and load as `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_player_gift: Option<WorldEntityId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub toy_rolls: BTreeMap<u64, [f32; 2]>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pressure_gates: BTreeMap<u64, crate::PressureGate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organism_records: Option<Vec<WorldOrganismRecord>>,
    /// Exact saves distinguish external actors from lives whose biology must
    /// be present. Older complete registries need no external-actor migration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_actor_ids: Option<Vec<OrganismId>>,
    #[serde(default)]
    pub ecology: EcologyState,
    #[serde(default)]
    pub voxel_backend: Option<PersistentVoxelWorldSaveState>,
    pub habitats: HabitatAuthority,
    #[serde(skip)]
    pub(crate) habitat_authority_was_missing: bool,
}

#[derive(Deserialize)]
struct WorldObjectSaveWire {
    #[serde(default)]
    schema_version: Option<u16>,
    id: WorldEntityId,
    label: String,
    kind: WorldObjectKind,
    organism_id: Option<OrganismId>,
    position: Vec3f,
    #[serde(default)]
    body_yaw: Option<f32>,
    #[serde(default)]
    head_yaw: Option<f32>,
    #[serde(default)]
    optical_opacity: Option<f32>,
    radius: f32,
    nutrition: f32,
    hazard_pain: f32,
    #[serde(default)]
    ingested_repair_v1: f32,
    token_id: Option<u32>,
    social_affinity: f32,
    teacher_channel: Option<TeacherPerceptionChannel>,
    consumed: bool,
    carried_by: Option<OrganismId>,
    #[serde(default)]
    activity_hold: bool,
    #[serde(default)]
    local_steering: Option<crate::LocalSteeringState>,
    #[serde(default)]
    grounded_physical: Option<GroundedPhysicalProperties>,
    #[serde(default)]
    inspection_panel: Option<crate::InspectionPanel>,
    #[serde(default)]
    tracking_provenance: Option<PhysicalTrackingProvenance>,
    #[serde(default)]
    tracking_key: Option<PhysicalTrackingKey>,
}

impl WorldObjectSaveWire {
    fn into_current(
        self,
        world_seed: u64,
        canonical_spawn_sequence: u64,
    ) -> Result<WorldObjectSaveState, &'static str> {
        let (grounded_physical, tracking_provenance, tracking_key) =
            match (self.schema_version, self.grounded_physical, self.tracking_provenance, self.tracking_key) {
                (Some(1 | WORLD_OBJECT_SAVE_SCHEMA_VERSION), Some(physical), Some(provenance), Some(key)) => {
                    physical.validate_contract().map_err(|_| "invalid grounded physical properties")?;
                    provenance.validate_contract().map_err(|_| "invalid physical tracking provenance")?;
                    if provenance.world_seed != world_seed || key != provenance.canonical_key() {
                        return Err("physical tracking provenance does not match world or key");
                    }
                    (physical, provenance, key)
                }
                (None, None, None, None) => {
                    let provenance = PhysicalTrackingProvenance {
                        schema_version: PHYSICAL_TRACKING_PROVENANCE_SCHEMA_VERSION,
                        world_seed,
                        zone_id: 0,
                        spawn_sequence: canonical_spawn_sequence,
                        lineage_key: self.organism_id.map_or(0, OrganismId::raw),
                    };
                    let key = provenance.canonical_key();
                    (
                        GroundedPhysicalProperties::deterministic_for_kind(self.kind, canonical_spawn_sequence),
                        provenance,
                        key,
                    )
                }
                (Some(_), _, _, _) => return Err("unsupported world-object save schema"),
                _ => return Err("partial grounded world-object provenance is forbidden"),
            };
        let (body_yaw, head_yaw, optical_opacity) =
            match (self.schema_version, self.body_yaw, self.head_yaw, self.optical_opacity) {
                (Some(WORLD_OBJECT_SAVE_SCHEMA_VERSION), Some(body), Some(head), Some(opacity)) => {
                    (body, head, opacity)
                }
                (Some(1) | None, None, None, None) => (0.0, 0.0, 1.0),
                _ => return Err("partial gaze or opacity state is forbidden"),
            };
        Ok(WorldObjectSaveState {
            schema_version: WORLD_OBJECT_SAVE_SCHEMA_VERSION,
            id: self.id,
            label: self.label,
            kind: self.kind,
            organism_id: self.organism_id,
            position: self.position,
            body_yaw,
            head_yaw,
            optical_opacity,
            radius: self.radius,
            nutrition: self.nutrition,
            hazard_pain: self.hazard_pain,
            ingested_repair_v1: self.ingested_repair_v1,
            token_id: self.token_id,
            social_affinity: self.social_affinity,
            teacher_channel: self.teacher_channel,
            consumed: self.consumed,
            carried_by: self.carried_by,
            activity_hold: self.activity_hold,
            local_steering: self.local_steering,
            grounded_physical,
            inspection_panel: self.inspection_panel,
            tracking_provenance,
            tracking_key,
        })
    }
}

impl<'de> Deserialize<'de> for WorldObjectSaveState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = WorldObjectSaveWire::deserialize(deserializer)?;
        let world_seed = wire
            .tracking_provenance
            .map(|provenance| provenance.world_seed)
            .ok_or_else(|| D::Error::custom("legacy world object requires world save context"))?;
        let spawn_sequence = wire
            .tracking_provenance
            .map(|provenance| provenance.spawn_sequence)
            .ok_or_else(|| D::Error::custom("missing physical tracking provenance"))?;
        wire.into_current(world_seed, spawn_sequence).map_err(D::Error::custom)
    }
}

fn deserialize_present_organism_records<'de, D>(deserializer: D) -> Result<Option<Vec<WorldOrganismRecord>>, D::Error>
where
    D: Deserializer<'de>,
{
    Vec::<WorldOrganismRecord>::deserialize(deserializer).map(Some)
}

impl<'de> Deserialize<'de> for WorldSaveState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            seed: u64,
            #[serde(default)]
            disable_age_death: bool,
            #[serde(default)]
            guided_evolution_v1: Option<crate::GuidedEvolutionStats>,
            #[serde(default)]
            terrain: Option<crate::TerrainBinding>,
            #[serde(default)]
            terrain_state: Option<crate::TerrainState>,
            #[serde(default)]
            island_climate: Option<crate::IslandClimate>,
            #[serde(default)]
            island_life: Option<crate::IslandLife>,
            tick: Tick,
            next_entity_id: u64,
            #[serde(default)]
            next_organism_id: Option<u64>,
            #[serde(default)]
            next_spawn_sequence: Option<u64>,
            objects: Vec<WorldObjectSaveWire>,
            last_touched_entities: Vec<WorldEntityId>,
            #[serde(default)]
            audible_utterances: Vec<AudibleUtterance>,
            #[serde(default)]
            next_utterance_id: Option<u64>,
            #[serde(default)]
            last_creature_utterance_ticks: Vec<(OrganismId, Tick)>,
            #[serde(default)]
            delivered_utterance_ticks: Vec<(OrganismId, UtteranceId, Tick)>,
            #[serde(default)]
            last_peer_reply_ticks: Vec<(OrganismId, Tick)>,
            #[serde(default)]
            peer_pushes: BTreeMap<u64, crate::PeerPush>,
            #[serde(default)]
            pending_player_care: BTreeMap<u64, BodyEventDelta>,
            #[serde(default)]
            last_player_care: BTreeMap<u64, crate::PlayerCareReceipt>,
            #[serde(default)]
            last_familiarity: BTreeMap<u64, crate::PlayerFamiliarity>,
            #[serde(default)]
            peer_scent_familiarity: Vec<crate::PeerScentFamiliarityRecord>,
            #[serde(default)]
            ingestion_observations: BTreeMap<u64, crate::IngestionObservation>,
            #[serde(default)]
            player_hold: Option<crate::headless::player_hand::PlayerHold>,
            #[serde(default)]
            last_player_gift: Option<WorldEntityId>,
            #[serde(default)]
            toy_rolls: BTreeMap<u64, [f32; 2]>,
            #[serde(default)]
            pressure_gates: BTreeMap<u64, crate::PressureGate>,
            #[serde(default, deserialize_with = "deserialize_present_organism_records")]
            organism_records: Option<Vec<WorldOrganismRecord>>,
            #[serde(default)]
            external_actor_ids: Option<Vec<OrganismId>>,
            #[serde(default)]
            ecology: EcologyState,
            #[serde(default)]
            voxel_backend: Option<PersistentVoxelWorldSaveState>,
            #[serde(default)]
            habitats: Option<HabitatAuthority>,
        }
        let mut wire = Wire::deserialize(deserializer)?;
        wire.objects
            .sort_by(|left, right| left.id.raw().cmp(&right.id.raw()).then_with(|| left.label.cmp(&right.label)));
        if let Some(records) = &mut wire.organism_records {
            records.sort_unstable_by_key(|record| record.organism_id().raw());
        }
        let mut objects = Vec::with_capacity(wire.objects.len());
        for (index, object) in wire.objects.into_iter().enumerate() {
            let spawn_sequence = u64::try_from(index)
                .ok()
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| D::Error::custom("world object count exceeds identity space"))?;
            objects.push(object.into_current(wire.seed, spawn_sequence).map_err(D::Error::custom)?);
        }
        let max_spawn_sequence =
            objects.iter().map(|object| object.tracking_provenance.spawn_sequence).max().unwrap_or(0);
        let next_spawn_sequence = match wire.next_spawn_sequence {
            Some(value) => value,
            None => max_spawn_sequence
                .checked_add(1)
                .ok_or_else(|| D::Error::custom("world spawn identity space exhausted"))?,
        };
        let max_utterance_id =
            wire.audible_utterances.iter().map(|utterance| utterance.utterance_id.raw()).max().unwrap_or(0);
        let next_utterance_id = wire.next_utterance_id.unwrap_or_else(|| max_utterance_id.saturating_add(1));
        let next_organism_id = match wire.next_organism_id {
            Some(value) => value,
            None => max_organism_id(&objects, wire.organism_records.as_deref())
                .checked_add(1)
                .ok_or_else(|| D::Error::custom("world organism identity space exhausted"))?,
        };
        let habitat_authority_was_missing = wire.habitats.is_none();
        let state = Self {
            seed: wire.seed,
            disable_age_death: wire.disable_age_death,
            guided_evolution_v1: wire.guided_evolution_v1,
            terrain: wire.terrain,
            terrain_state: wire.terrain_state,
            island_climate: wire.island_climate,
            island_life: wire.island_life,
            tick: wire.tick,
            next_entity_id: wire.next_entity_id,
            next_organism_id,
            next_spawn_sequence,
            next_utterance_id,
            objects,
            last_touched_entities: wire.last_touched_entities,
            audible_utterances: wire.audible_utterances,
            last_creature_utterance_ticks: wire.last_creature_utterance_ticks,
            delivered_utterance_ticks: wire.delivered_utterance_ticks,
            last_peer_reply_ticks: wire.last_peer_reply_ticks,
            peer_pushes: wire.peer_pushes,
            pending_player_care: wire.pending_player_care,
            last_player_care: wire.last_player_care,
            last_familiarity: wire.last_familiarity,
            peer_scent_familiarity: wire.peer_scent_familiarity,
            ingestion_observations: wire.ingestion_observations,
            player_hold: wire.player_hold,
            last_player_gift: wire.last_player_gift,
            toy_rolls: wire.toy_rolls,
            pressure_gates: wire.pressure_gates,
            organism_records: wire.organism_records,
            external_actor_ids: wire.external_actor_ids,
            ecology: wire.ecology,
            voxel_backend: wire.voxel_backend,
            habitats: wire.habitats.unwrap_or_default(),
            habitat_authority_was_missing,
        };
        state.validate_organism_records().map_err(|error| D::Error::custom(error.to_string()))?;
        Ok(state)
    }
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
    pub school: SchoolSaveState,
    pub adapter_remap: AdapterRemapTable,
    pub generated_weight_asset_refs: Vec<String>,
    pub etf_prototype_asset_refs: Vec<String>,
    pub packed_log_schema_version: u16,
}

impl PortableSaveFile {
    pub fn from_headless_world(
        save_id: impl Into<String>,
        world: &HeadlessWorld,
        config: RuntimeConfig,
        assets: AssetManifest,
        creatures: Vec<CreatureSaveState>,
    ) -> Result<Self, PersistenceError> {
        let generated_weight_asset_refs =
            creatures.iter().filter_map(|creature| creature.weights.generated_weight_asset_id.clone()).collect();
        let mut world_state = world.save_state();
        world_state.populate_default_habitat_memberships_if_unassigned(&creatures)?;
        world_state.voxel_backend = Some(
            migrated_voxel_backend_for_world(&world_state, PersistentVoxelProfileId::MinimumSettings30x30)
                .map_err(PersistenceError::Contract)?,
        );
        let save = Self {
            schema: P34_SAVE_FILE_SCHEMA.to_string(),
            schema_version: P34_SAVE_FILE_SCHEMA_VERSION,
            save_id: save_id.into(),
            deterministic_seed: world.seed(),
            config,
            gpu_runtime: None,
            assets,
            world: world_state,
            creatures,
            school: SchoolSaveState::default(),
            adapter_remap: AdapterRemapTable::default(),
            generated_weight_asset_refs,
            etf_prototype_asset_refs: Vec::new(),
            packed_log_schema_version: PACKED_EXPERIENCE_SCHEMA_VERSION,
        };
        Ok(save)
    }
    pub fn from_json_str(text: &str) -> Result<Self, PersistenceError> {
        // A current checkpoint can be decoded straight into its typed banks. Only migrations
        // and schema diagnostics need an additional, mutable JSON tree.
        let mut save = match serde_json::from_str::<Self>(text) {
            Ok(save)
                if save.schema == P34_SAVE_FILE_SCHEMA
                    && save.schema_version == P34_SAVE_FILE_SCHEMA_VERSION
                    && text.trim_start().starts_with('{') =>
            {
                save
            }
            _ => Self::decode_versioned_save(text)?,
        };
        // WorldSaveState already checked the registry. Recheck only after migration changes membership.
        if save.world.habitat_authority_was_missing {
            save.world.habitats = HabitatAuthority::default();
            save.world.populate_default_habitat_memberships_if_unassigned(&save.creatures)?;
            save.world.habitat_authority_was_missing = false;
            save.world.validate_organism_records()?;
        }
        Ok(save)
    }
    fn decode_versioned_save(text: &str) -> Result<Self, PersistenceError> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        let actual_schema = value.get("schema").and_then(serde_json::Value::as_str).unwrap_or_default();
        if actual_schema != P34_SAVE_FILE_SCHEMA {
            return Err(PersistenceError::Schema { expected: P34_SAVE_FILE_SCHEMA, actual: actual_schema.to_string() });
        }
        let actual_version = value
            .get("schema_version")
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u16::try_from(value).ok())
            .unwrap_or_default();
        if actual_version > P34_SAVE_FILE_SCHEMA_VERSION {
            return Err(PersistenceError::SchemaVersion {
                schema: P34_SAVE_FILE_SCHEMA,
                expected: P34_SAVE_FILE_SCHEMA_VERSION,
                actual: actual_version,
            });
        }
        let migrated = match (actual_version, P34_SAVE_FILE_SCHEMA_VERSION) {
            (actual, current) if actual == current => value,
            (1, 3) => {
                let value = migrate_portable_save_v1_to_v2(value)?;
                migrate_portable_save_v2_to_v3(value)?
            }
            (2, 3) => migrate_portable_save_v2_to_v3(value)?,
            _ => {
                return Err(PersistenceError::MigrationUnsupported {
                    from_schema_version: actual_version,
                    to_schema_version: P34_SAVE_FILE_SCHEMA_VERSION,
                });
            }
        };
        Ok(serde_json::from_value(migrated)?)
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        Self::from_json_str(&fs::read_to_string(path)?)
    }
    pub fn to_json_string_pretty(&self) -> Result<String, PersistenceError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Publish a complete sibling file so failures before replacement preserve
    /// the previous save. Staging also counts against any shared output budget.
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), PersistenceError> {
        atomic_save::write(path.as_ref(), self)
    }
    pub fn validate_with_asset_root(&self, root: impl AsRef<Path>) -> Result<(), PersistenceError> {
        self.validate_inner(Some(root.as_ref()))
    }
    /// Validate every in-memory save, world, creature, habitat, and reference
    /// invariant without re-hashing unchanged asset files on disk. Callers must
    /// only use this when `self.assets` has already been verified against the
    /// same asset root for this save generation.
    pub fn validate_in_memory_contract(&self) -> Result<(), PersistenceError> {
        self.validate_inner(None)
    }
    fn validate_inner(&self, root: Option<&Path>) -> Result<(), PersistenceError> {
        require_named_schema(&self.schema, P34_SAVE_FILE_SCHEMA, self.schema_version, P34_SAVE_FILE_SCHEMA_VERSION)?;
        if self.save_id.is_empty() || self.deterministic_seed == 0 {
            return Err(PersistenceError::InvalidConfig {
                field: "save_id/deterministic_seed",
                message: "save id and deterministic seed are required",
            });
        }
        if self.deterministic_seed != self.world.seed || self.deterministic_seed != self.config.deterministic_seed {
            return Err(PersistenceError::InvalidConfig {
                field: "deterministic_seed",
                message: "save, world, and config seeds must agree",
            });
        }
        self.config.validate()?;
        if let Some(gpu_runtime) = &self.gpu_runtime {
            self.validate_gpu_runtime_state(gpu_runtime)?;
        }
        if let Some(root) = root {
            self.assets.validate_with_root(root)?;
        } else {
            self.assets.validate_in_memory()?;
        }
        self.world.validate()?;
        self.adapter_remap.validate()?;
        self.school.validate()?;
        require_version(SchemaKind::PackedLog, PACKED_EXPERIENCE_SCHEMA_VERSION, self.packed_log_schema_version)?;
        for creature in &self.creatures {
            creature.validate(&self.assets, self.world.seed)?;
            if let Some(root) = root {
                if creature.composite_genetics.is_some() {
                    self.load_composite_genetic_birth(creature.organism_id, root)?;
                }
                if creature.lifetime_state_asset.is_some() {
                    self.load_creature_lifetime_state(creature.organism_id, root)?;
                }
            }
        }
        self.validate_creature_summaries_against_organism_records()?;
        self.world.habitats.validate_at_tick(&creature_ids(&self.creatures)?, self.world.tick)?;
        for asset_id in self.generated_weight_asset_refs.iter().chain(self.etf_prototype_asset_refs.iter()) {
            require_asset_reference(&self.assets, asset_id)?;
        }
        Ok(())
    }
    fn validate_creature_summaries_against_organism_records(&self) -> Result<(), PersistenceError> {
        let Some(records) = &self.world.organism_records else {
            return Ok(());
        };
        if self.creatures.is_empty() {
            return Ok(());
        }
        // Public save fields can be edited between validation and restore. Mark
        // duplicate IDs as ambiguous rather than picking the last record.
        let mut by_id = BTreeMap::new();
        for record in records {
            by_id.entry(record.organism_id().raw()).and_modify(|entry| *entry = None).or_insert(Some(record));
        }
        for creature in &self.creatures {
            let Some(Some(record)) = by_id.get(&creature.organism_id.raw()) else {
                return Err(PersistenceError::InvalidConfig {
                    field: "creature.organism_id",
                    message: "creature summary must match exactly one world organism record",
                });
            };
            let biochemistry = record.biochemistry();
            let mismatch = if creature.genome_id != record.genome().id {
                "creature.genome_id"
            } else if creature.brain_class.default_class_id() != record.genome().foundation.brain_class_id {
                "creature.brain_class"
            } else if creature.mind.tick != biochemistry.tick {
                "creature.mind.tick"
            } else if creature.mind.homeostasis != biochemistry.homeostasis {
                "creature.mind.homeostasis"
            } else if creature.development_tick != biochemistry.development.last_update_tick {
                "creature.development_tick"
            } else {
                continue;
            };
            return Err(PersistenceError::InvalidConfig {
                field: mismatch,
                message: "creature summary disagrees with world organism record",
            });
        }
        Ok(())
    }
    pub fn load_composite_genetic_birth(
        &self,
        organism_id: OrganismId,
        root: impl AsRef<Path>,
    ) -> Result<LoadedCompositeGeneticBirth, PersistenceError> {
        let creature = self.creature(organism_id)?;
        let reference = creature.composite_genetics.as_ref().ok_or(PersistenceError::InvalidConfig {
            field: "creature.composite_genetics",
            message: "creature has no composite genetic asset reference",
        })?;
        reference.validate(&self.assets)?;
        let genome_entry = self.assets.entry(&reference.creature_genome_asset_id)?;
        let foundation_entry = self.assets.entry(&reference.foundation_asset_id)?;
        if genome_entry.kind != AssetKind::CompositeGenome || foundation_entry.kind != AssetKind::FoundationWeights {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.composite_genetics",
                message: "composite genome and foundation asset kinds must match",
            });
        }
        let creature_genome =
            serde_json::from_slice::<CreatureGenome>(&fs::read(root.as_ref().join(&genome_entry.relative_path))?)?;
        creature_genome.validate_contract()?;
        let foundation =
            FoundationWeightAsset::decode_canonical(&fs::read(root.as_ref().join(&foundation_entry.relative_path))?)?;
        let manifest = foundation.manifest();
        if creature_genome.id != creature.genome_id
            || creature_genome.foundation.foundation_id != manifest.foundation_id().raw()
            || u32::from(creature_genome.foundation.version) != manifest.foundation_version().raw()
            || creature_genome.foundation.compatibility_family_id != manifest.compatibility_family_id().raw()
        {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.composite_genetics",
                message: "composite genome identity does not match creature or foundation",
            });
        }
        let expressed = creature_genome.express()?;
        let development =
            expressed.development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks)))?;
        let capacity = BrainCapacityClass::production_for_id(creature_genome.foundation.brain_class_id)?;
        let profile = composite_birth_profile(&creature_genome, &foundation)?;
        let phenotype = if foundation.is_n2048_experimental_graph() {
            if capacity.id() != BrainCapacityClass::N2048_ID || foundation.manifest().sensor_profile() != profile {
                return Err(ScaffoldContractError::PhenotypeCompile.into());
            }
            PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
                expressed.brain_genome.clone(),
                development.clone(),
                foundation.clone(),
            )?
            .0
        } else {
            PhenotypeCompiler::compile_from_foundation_asset(
                &expressed.brain_genome,
                &capacity,
                &development,
                profile,
                &foundation,
            )?
        };
        if phenotype.phenotype_hash() != reference.phenotype_hash {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.composite_genetics.phenotype_hash",
                message: "restored composite genome phenotype hash does not match save",
            });
        }
        Ok(LoadedCompositeGeneticBirth { creature_genome, foundation, phenotype_hash: phenotype.phenotype_hash() })
    }
    pub fn load_creature_lifetime_state(
        &self,
        organism_id: OrganismId,
        root: impl AsRef<Path>,
    ) -> Result<CreatureLifetimeStateAsset, PersistenceError> {
        let creature = self.creature(organism_id)?;
        let reference = creature.lifetime_state_asset.as_ref().ok_or(PersistenceError::InvalidConfig {
            field: "creature.lifetime_state_asset",
            message: "creature has no lifetime-state asset reference",
        })?;
        reference.validate(&self.assets)?;
        let entry = self.assets.entry(&reference.asset_id)?;
        if entry.kind != AssetKind::LifetimeState {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.lifetime_state_asset",
                message: "lifetime-state reference has the wrong asset kind",
            });
        }
        let state =
            serde_json::from_slice::<CreatureLifetimeStateAsset>(&fs::read(root.as_ref().join(&entry.relative_path))?)?;
        state.validate()?;
        let memory_ids = state.memory_records.iter().map(|record| record.memory_id).collect::<Vec<_>>();
        if state.organism_id != organism_id
            || usize::try_from(creature.mind.memory_record_count).ok() != Some(state.memory_records.len())
            || creature.mind.memory_source_ids != memory_ids
            || usize::try_from(creature.weights.lifetime_consolidated_entries).ok()
                != Some(state.lifetime_weight_values.len())
        {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.lifetime_state_asset",
                message: "lifetime-state payload does not match creature summary",
            });
        }
        Ok(state)
    }
    fn creature(&self, organism_id: OrganismId) -> Result<&CreatureSaveState, PersistenceError> {
        self.creatures.iter().find(|creature| creature.organism_id == organism_id).ok_or(
            PersistenceError::InvalidConfig {
                field: "creature.organism_id",
                message: "save has no creature with the requested organism id",
            },
        )
    }
    pub fn restore_headless_world(&self) -> Result<HeadlessWorld, PersistenceError> {
        self.validate_creature_summaries_against_organism_records()?;
        self.world.habitats.validate_at_tick(&creature_ids(&self.creatures)?, self.world.tick)?;
        self.world.restore()
    }

    /// Replaces only the engine-neutral world snapshot while preserving the
    /// save's configuration, assets, creatures, school state, adapter remaps,
    /// and renderer-owned voxel snapshot. GPU checkpoint publication uses this
    /// at an explicit sealed boundary so the world tick and every brain
    /// checkpoint remain one atomic portable-save generation.
    pub fn replace_headless_world_snapshot(&mut self, world: &HeadlessWorld) -> Result<(), PersistenceError> {
        self.exchange_headless_world_snapshot(world).map(drop)
    }

    /// Like [`Self::replace_headless_world_snapshot`], returning the previous snapshot
    /// so checkpoint admission can compare both worlds without cloning the save.
    pub fn exchange_headless_world_snapshot(
        &mut self,
        world: &HeadlessWorld,
    ) -> Result<WorldSaveState, PersistenceError> {
        if world.seed() != self.deterministic_seed || world.seed() != self.config.deterministic_seed {
            return Err(PersistenceError::InvalidConfig {
                field: "deterministic_seed",
                message: "replacement world must preserve the save seed",
            });
        }
        let voxel_backend = self.world.voxel_backend.clone();
        let mut candidate = world.save_state();
        candidate.voxel_backend = voxel_backend;
        candidate.populate_default_habitat_memberships_if_unassigned(&self.creatures)?;
        candidate.validate()?;
        let previous = std::mem::replace(&mut self.world, candidate);
        if let Some(gpu_runtime) = self.gpu_runtime.as_mut() {
            gpu_runtime.last_safe_checkpoint.world_tick = self.world.tick;
        }
        Ok(previous)
    }
    pub fn require_voxel_backend(&self) -> Result<&PersistentVoxelWorldSaveState, PersistenceError> {
        match &self.world.voxel_backend {
            Some(voxel_backend) => {
                voxel_backend.validate().map_err(PersistenceError::Contract)?;
                Ok(voxel_backend)
            }
            None => Err(PersistenceError::MigrationUnsupported {
                from_schema_version: self.schema_version,
                to_schema_version: self.schema_version,
            }),
        }
    }
    pub fn with_migrated_voxel_backend(&self, profile_id: PersistentVoxelProfileId) -> Result<Self, PersistenceError> {
        self.clone().into_migrated_voxel_backend(profile_id)
    }
    pub fn into_migrated_voxel_backend(
        mut self,
        profile_id: PersistentVoxelProfileId,
    ) -> Result<Self, PersistenceError> {
        let regenerate = self.world.voxel_backend.as_ref().is_none_or(|backend| backend.profile_id != profile_id);
        if regenerate {
            self.world.voxel_backend =
                Some(migrated_voxel_backend_for_world(&self.world, profile_id).map_err(PersistenceError::Contract)?);
        }
        Ok(self)
    }
    pub fn with_gpu_runtime_state(&self, gpu_runtime: GpuRuntimeSaveState) -> Result<Self, PersistenceError> {
        self.validate_gpu_runtime_state(&gpu_runtime)?;
        let mut save = self.clone();
        save.gpu_runtime = Some(gpu_runtime);
        Ok(save)
    }
    pub fn into_gpu_runtime_state(mut self, gpu_runtime: GpuRuntimeSaveState) -> Result<Self, PersistenceError> {
        self.validate_gpu_runtime_state(&gpu_runtime)?;
        self.gpu_runtime = Some(gpu_runtime);
        Ok(self)
    }
    fn validate_gpu_runtime_state(&self, gpu_runtime: &GpuRuntimeSaveState) -> Result<(), PersistenceError> {
        gpu_runtime.validate()?;
        if gpu_runtime.last_safe_checkpoint.save_id != self.save_id
            || gpu_runtime.last_safe_checkpoint.world_tick != self.world.tick
        {
            return Err(PersistenceError::InvalidConfig {
                field: "gpu_runtime.last_safe_checkpoint",
                message: "GPU runtime checkpoint must match save id and world tick",
            });
        }
        Ok(())
    }
}

impl CreatureSaveState {
    fn validate(&self, assets: &AssetManifest, world_seed: u64) -> Result<(), PersistenceError> {
        self.organism_id.validate()?;
        self.genome_id.validate()?;
        if self.brain_class.neuron_count().is_none() {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.brain_class",
                message: "creature save requires canonical brain class",
            });
        }
        self.appearance.validate()?;
        self.mind.validate()?;
        self.weights.validate(assets)?;
        if let Some(reference) = &self.composite_genetics {
            reference.validate(assets)?;
        }
        if let Some(reference) = &self.lifetime_state_asset {
            reference.validate(assets)?;
        }
        if self.learning.lamarckian_mode_enabled {
            return Err(PersistenceError::InvalidConfig {
                field: "learning.lamarckian_mode_enabled",
                message: "portable saves do not support Lamarckian inheritance",
            });
        }
        if let Some(gpu_brain) = &self.gpu_brain {
            gpu_brain.validate()?;
            gpu_brain.validate_asset_manifest(assets)?;
            let expected_class = match self.brain_class {
                BrainScaleTier::Nano512 => alife_core::BrainCapacityClass::N512_ID,
                BrainScaleTier::Small1024 => alife_core::BrainCapacityClass::N1024_ID,
                BrainScaleTier::Standard2048 => alife_core::BrainCapacityClass::N2048_ID,
                _ => {
                    return Err(PersistenceError::InvalidConfig {
                        field: "creature.gpu_brain.capacity_class_id",
                        message: "GPU checkpoint requires a promoted production brain class",
                    });
                }
            };
            if gpu_brain.organism_id != self.organism_id
                || gpu_brain.capacity_class_id != expected_class
                || gpu_brain.tracked_objects.world_seed != world_seed
            {
                return Err(PersistenceError::InvalidConfig {
                    field: "creature.gpu_brain",
                    message: "GPU checkpoint identity must match its creature record",
                });
            }
        }
        Ok(())
    }
}

impl CompositeGeneticSaveRef {
    fn validate(&self, assets: &AssetManifest) -> Result<(), PersistenceError> {
        if self.schema_version != 1
            || self.creature_genome_asset_id.is_empty()
            || self.foundation_asset_id.is_empty()
            || self.creature_genome_asset_id == self.foundation_asset_id
            || self.phenotype_hash.0 == [0; 4]
        {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.composite_genetics",
                message: "composite genetic asset reference is invalid",
            });
        }
        require_asset_reference(assets, &self.creature_genome_asset_id)?;
        require_asset_reference(assets, &self.foundation_asset_id)
    }
}

impl CreatureLifetimeStateSaveRef {
    fn validate(&self, assets: &AssetManifest) -> Result<(), PersistenceError> {
        if self.schema_version != 1 || self.asset_id.is_empty() {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.lifetime_state_asset",
                message: "lifetime-state asset reference is invalid",
            });
        }
        require_asset_reference(assets, &self.asset_id)
    }
}

impl CreatureLifetimeStateAsset {
    fn validate(&self) -> Result<(), PersistenceError> {
        self.organism_id.validate()?;
        if self.schema_version != 1
            || self.memory_records.len() > 65_536
            || self.lifetime_weight_values.len() > 1_048_576
        {
            return Err(PersistenceError::InvalidConfig {
                field: "creature.lifetime_state",
                message: "lifetime-state asset schema or bounds are invalid",
            });
        }
        let mut memory_ids = BTreeSet::new();
        for record in &self.memory_records {
            record.memory_id.validate()?;
            record.source_organism_id.validate()?;
            if record.value_q16 > 65_535 || !memory_ids.insert(record.memory_id.0) {
                return Err(PersistenceError::InvalidConfig {
                    field: "creature.lifetime_state.memory_records",
                    message: "lifetime memory identity or value is invalid",
                });
            }
        }
        let mut synapse_indices = BTreeSet::new();
        for weight in &self.lifetime_weight_values {
            if !weight.value.is_finite() || weight.value == 0.0 || !synapse_indices.insert(weight.synapse_index) {
                return Err(PersistenceError::InvalidConfig {
                    field: "creature.lifetime_state.lifetime_weight_values",
                    message: "lifetime weight identity or value is invalid",
                });
            }
        }
        Ok(())
    }
}

impl CreatureMindSaveSummary {
    fn validate(&self) -> Result<(), PersistenceError> {
        self.homeostasis.validate_contract()?;
        if self.homeostasis.tick != self.tick {
            return Err(PersistenceError::InvalidConfig {
                field: "mind.homeostasis.tick",
                message: "homeostasis tick must match mind tick",
            });
        }
        if self.sleep_state_label.is_empty() {
            return Err(PersistenceError::InvalidConfig {
                field: "mind.sleep_state_label",
                message: "sleep state label is required",
            });
        }
        for id in &self.memory_source_ids {
            id.validate()?;
        }
        Ok(())
    }
}

impl WeightLayerSaveSummary {
    fn validate(&self, assets: &AssetManifest) -> Result<(), PersistenceError> {
        if self.genetic_layer_mutable {
            return Err(PersistenceError::GeneticLayerMutable);
        }
        PortableAssetDigest(self.genetic_fixed_digest.clone()).validate_format()?;
        if let Some(asset_id) = &self.generated_weight_asset_id {
            require_asset_reference(assets, asset_id)?;
        }
        Ok(())
    }
}

impl SchoolSaveState {
    fn validate(&self) -> Result<(), PersistenceError> {
        require_version(SchemaKind::TeacherSchool, SchemaVersions::CURRENT.teacher_school.raw(), self.schema_version)?;
        if self.teacher_private_state_saved {
            return Err(PersistenceError::InvalidConfig {
                field: "school.teacher_private_state_saved",
                message: "teacher-private state must not be in portable saves",
            });
        }
        Ok(())
    }
}

impl AdapterRemapTable {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        let mut stable_ids = BTreeSet::new();
        for entry in &self.entries {
            entry.stable_world_entity_id.validate()?;
            if entry.adapter_namespace.is_empty() || entry.adapter_slot.is_empty() {
                return Err(PersistenceError::InvalidConfig {
                    field: "adapter_remap",
                    message: "namespace and slot are required",
                });
            }
            if !stable_ids.insert(entry.stable_world_entity_id.raw()) {
                return Err(PersistenceError::InvalidConfig {
                    field: "adapter_remap",
                    message: "duplicate stable entity remap",
                });
            }
        }
        Ok(())
    }
}

fn creature_ids(creatures: &[CreatureSaveState]) -> Result<Vec<OrganismId>, PersistenceError> {
    let mut seen = BTreeSet::new();
    let mut ids = Vec::with_capacity(creatures.len());
    for creature in creatures {
        if !creature.organism_id.is_valid() {
            return Err(PersistenceError::Habitat(HabitatAuthorityError::UnknownCreature(creature.organism_id)));
        }
        if !seen.insert(creature.organism_id.raw()) {
            return Err(PersistenceError::InvalidConfig {
                field: "creatures.organism_id",
                message: "creature organism ids must be unique",
            });
        }
        ids.push(creature.organism_id);
    }
    Ok(ids)
}

fn max_organism_id(objects: &[WorldObjectSaveState], records: Option<&[WorldOrganismRecord]>) -> u64 {
    objects
        .iter()
        .filter(|object| object.kind == WorldObjectKind::Agent)
        .filter_map(|object| object.organism_id.map(OrganismId::raw))
        .chain(records.into_iter().flatten().map(|record| record.organism_id().raw()))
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
            for organism_id in &ids {
                self.habitats.register_creature(*organism_id, HabitatId::DEFAULT_WILD, Tick::ZERO)?;
            }
        }
        self.habitats.validate_at_tick(&ids, self.tick)?;
        Ok(())
    }
    fn validate_organism_records(&self) -> Result<SavedOrganisms<'_>, PersistenceError> {
        let invalid = || PersistenceError::Contract(ScaffoldContractError::InvalidId);
        if self.next_organism_id <= max_organism_id(&self.objects, self.organism_records.as_deref()) {
            return Err(invalid());
        }
        let mut registered = BTreeMap::new();
        let Some(records) = &self.organism_records else {
            if self.external_actor_ids.is_some() {
                return Err(invalid());
            }
            return Ok(registered);
        };
        // Validate borrowed records in place. Only a live world needs an owned registry.
        let mut entities = BTreeSet::new();
        for record in records {
            record.validate_contract()?;
            if registered.insert(record.organism_id().raw(), record).is_some()
                || !entities.insert(record.world_entity_id().raw())
            {
                return Err(invalid());
            }
        }
        entities.clear();
        let mut agents = BTreeMap::new();
        for object in &self.objects {
            if !entities.insert(object.id.raw()) {
                return Err(invalid());
            }
            if object.kind == WorldObjectKind::Agent {
                let id = object.organism_id.ok_or_else(invalid)?;
                id.validate()?;
                if agents.insert(id.raw(), object.id).is_some() {
                    return Err(invalid());
                }
            }
        }
        // Consume each agent exactly once. Missing biology cannot silently
        // promote a creature to an external teacher, even on older saves.
        for (&id, record) in &registered {
            if agents.remove(&id) != Some(record.world_entity_id()) {
                return Err(invalid());
            }
        }
        for id in self.external_actor_ids.iter().flatten() {
            id.validate()?;
            if agents.remove(&id.raw()).is_none() {
                return Err(invalid());
            }
        }
        if !agents.is_empty()
            || self.habitats.memberships().iter().any(|m| !registered.contains_key(&m.organism_id.raw()))
        {
            return Err(invalid());
        }
        Ok(registered)
    }
    fn validate(&self) -> Result<(), PersistenceError> {
        self.validate_with_terrain().map(drop)
    }

    /// Terrain restoration is itself part of validation. Keep the checked surface
    /// for the world being constructed from this exact snapshot.
    pub(crate) fn validate_with_terrain(&self) -> Result<Option<crate::WorldTerrain>, PersistenceError> {
        if self.seed == 0 {
            return Err(PersistenceError::InvalidConfig { field: "world.seed", message: "world seed must be nonzero" });
        }
        let terrain = crate::WorldTerrain::restore(self.terrain, self.terrain_state.as_ref())?;
        self.validate_toy_rolls()?;
        self.validate_pressure_gates(terrain.as_ref())?;
        let mut objects = BTreeMap::new();
        let mut labels = BTreeSet::new();
        let mut max_id = 0_u64;
        let mut spawn_sequences = BTreeSet::new();
        let mut max_spawn_sequence = 0_u64;
        for object in &self.objects {
            object.validate()?;
            if objects.insert(object.id.raw(), object).is_some() || !labels.insert(&object.label) {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
            max_id = max_id.max(object.id.raw());
            if object.tracking_provenance.world_seed != self.seed
                || !spawn_sequences.insert(object.tracking_provenance.spawn_sequence)
            {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
            max_spawn_sequence = max_spawn_sequence.max(object.tracking_provenance.spawn_sequence);
        }
        if self.next_entity_id <= max_id || (self.objects.is_empty() && self.next_entity_id == 0) {
            return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
        }
        if self.next_spawn_sequence == 0 || self.next_spawn_sequence <= max_spawn_sequence {
            return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
        }
        self.validate_speech_clock()?;
        self.validate_speech_cooldowns()?;
        self.validate_last_player_gift()?;
        for touched in &self.last_touched_entities {
            touched.validate()?;
            if !objects.contains_key(&touched.raw()) {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
        }
        for utterance in &self.audible_utterances {
            utterance.validate_contract()?;
            if utterance.emitted_tick.raw() > self.tick.raw() || utterance.expires_after_tick.raw() < self.tick.raw() {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidPerceptionFrame));
            }
        }
        self.ecology.validate()?;
        for c in &self.ecology.autonomous_critters {
            if c.last_tick.raw() > self.tick.raw()
                || !objects
                    .get(&c.object_id.raw())
                    .is_some_and(|o| o.kind == WorldObjectKind::Food && o.organism_id.is_none())
            {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
        }
        if let Some(voxel_backend) = &self.voxel_backend {
            if voxel_backend.world_seed != self.seed {
                return Err(PersistenceError::InvalidConfig {
                    field: "world.voxel_backend.world_seed",
                    message: "voxel backend seed must match world seed",
                });
            }
            voxel_backend.validate().map_err(PersistenceError::Contract)?;
        }
        for resource in &self.ecology.resources {
            if !objects.contains_key(&resource.object_id.raw()) {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
        }
        let records = self.validate_organism_records()?;
        for (id, observation) in &self.ingestion_observations {
            observation.validate_at(self.tick)?;
            if !self
                .objects
                .iter()
                .any(|object| object.kind == WorldObjectKind::Agent && object.organism_id == Some(OrganismId(*id)))
                || records.get(id).is_some_and(|record| !record.lifecycle().is_alive())
            {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
        }
        let has_records = self.organism_records.is_some();
        let external_actors: BTreeSet<u64> = self
            .objects
            .iter()
            .filter(|object| object.kind == WorldObjectKind::Agent)
            .filter_map(|object| object.organism_id.map(OrganismId::raw))
            .filter(|id| !records.contains_key(id))
            .collect();
        self.validate_interactions(|id| {
            has_records && id > 0 && id < self.next_organism_id && !external_actors.contains(&id)
        })?;
        let habitat_creatures =
            self.habitats.memberships().iter().map(|membership| membership.organism_id).collect::<Vec<_>>();
        self.habitats.validate_at_tick(&habitat_creatures, self.tick)?;
        Ok(terrain)
    }
    pub(crate) fn validate_last_player_gift(&self) -> Result<(), ScaffoldContractError> {
        let Some(id) = self.last_player_gift else {
            return Ok(());
        };
        id.validate()?;
        if id.raw() >= self.next_entity_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        if let Some(object) = self.objects.iter().find(|object| object.id == id) {
            if !matches!(object.kind, WorldObjectKind::Food | WorldObjectKind::Ball) {
                return Err(ScaffoldContractError::InvalidId);
            }
        } else if let Some(stored) = self
            .island_life
            .as_ref()
            .and_then(|life| life.dressing.as_ref())
            .and_then(|dressing| dressing.satchel.get(&id.raw()))
        {
            if stored.object.id != id || !matches!(stored.object.kind, WorldObjectKind::Food | WorldObjectKind::Ball) {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        Ok(())
    }
    pub(crate) fn validate_speech_clock(&self) -> Result<(), ScaffoldContractError> {
        let max_utterance_id =
            self.audible_utterances.iter().map(|utterance| utterance.utterance_id.raw()).max().unwrap_or(0);
        if self.next_utterance_id == 0 || self.next_utterance_id <= max_utterance_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }
    pub(crate) fn validate_speech_cooldowns(&self) -> Result<(), ScaffoldContractError> {
        let mut last_spoken = BTreeMap::new();
        for (organism, tick) in &self.last_creature_utterance_ticks {
            organism.validate()?;
            if tick.raw() > self.tick.raw() || last_spoken.insert(organism.raw(), tick.raw()).is_some() {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        let mut replies = BTreeSet::new();
        for &(speaker, tick) in &self.last_peer_reply_ticks {
            if last_spoken.get(&speaker.raw()).is_none_or(|&last| tick.raw() > last) || !replies.insert(speaker.raw()) {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        if self.delivered_utterance_ticks.is_empty() {
            return Ok(());
        }
        let messages: BTreeMap<_, _> = self.audible_utterances.iter().map(|u| (u.utterance_id, u)).collect();
        let listeners: BTreeSet<_> = self.objects.iter().filter_map(|o| o.organism_id.map(OrganismId::raw)).collect();
        let mut seen = BTreeSet::new();
        for &(listener, id, heard) in &self.delivered_utterance_ticks {
            let utterance = messages.get(&id).ok_or(ScaffoldContractError::InvalidId)?;
            if !listeners.contains(&listener.raw())
                || !seen.insert((listener.raw(), id))
                || utterance.speaker_id == Some(listener)
                || utterance.addressee.is_some_and(|to| to != listener)
                || heard.raw() < utterance.emitted_tick.raw()
                || heard.raw() > self.tick.raw()
            {
                return Err(ScaffoldContractError::InvalidPerceptionFrame);
            }
        }
        Ok(())
    }
    pub(crate) fn validate_interactions(&self, is_alive: impl Fn(u64) -> bool) -> Result<(), ScaffoldContractError> {
        for (&actor, push) in &self.peer_pushes {
            push.validate(actor, self.tick)?;
        }
        for (id, event) in &self.pending_player_care {
            event.validate_contract()?;
            if !is_alive(*id)
                || event.energy != 0.0
                || (event.damage != 0.0 && event.damage != 0.02)
                || event.temperature_stress != 0.0
                || event.nutrition != 0.0
                || event.ingested_repair_v1 != 0.0
                || event.play_stimulation != 0.0
                || event.perceived_novelty != 0.0
                || event.investigation != 0.0
                || event.sleep_recovery != 0.0
                || event.mating_opportunity != 0.0
                || event.mate_scent != 0.0
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        Ok(())
    }
    fn restore(&self) -> Result<HeadlessWorld, PersistenceError> {
        HeadlessWorld::from_portable_world(self)
    }
}

impl WorldObjectSaveState {
    pub(crate) fn validate(&self) -> Result<(), PersistenceError> {
        if self.schema_version != WORLD_OBJECT_SAVE_SCHEMA_VERSION {
            return Err(PersistenceError::SchemaVersion {
                schema: "alife.world_object.v2",
                expected: WORLD_OBJECT_SAVE_SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        self.id.validate()?;
        crate::headless::food_consequences::validate_food_repair(self.kind, self.ingested_repair_v1)?;
        if self.label.is_empty() {
            return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
        }
        if let Some(id) = self.organism_id {
            id.validate()?;
        }
        if let Some(id) = self.carried_by {
            id.validate()?;
        }
        if self.activity_hold && (self.carried_by.is_none() || self.consumed) {
            return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
        }
        if let Some(state) = self.local_steering {
            state.validate()?;
            if self.kind != WorldObjectKind::Agent {
                return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
            }
        }
        self.position.validate()?;
        if !self.body_yaw.is_finite()
            || !self.head_yaw.is_finite()
            || self.head_yaw.abs() > 70.0_f32.to_radians()
            || !self.optical_opacity.is_finite()
            || !(0.0..=1.0).contains(&self.optical_opacity)
        {
            return Err(PersistenceError::Contract(ScaffoldContractError::ScalarOutOfRange));
        }
        self.grounded_physical.validate_contract()?;
        if let Some(panel) = self.inspection_panel {
            panel.validate(self.kind, self.grounded_physical.material)?;
        }
        self.tracking_provenance.validate_contract()?;
        if self.tracking_key != self.tracking_provenance.canonical_key() {
            return Err(PersistenceError::Contract(ScaffoldContractError::InvalidId));
        }
        for value in [self.radius, self.nutrition, self.hazard_pain, self.social_affinity] {
            if !value.is_finite() {
                return Err(PersistenceError::Contract(ScaffoldContractError::NonFiniteFloat));
            }
        }
        if self.radius <= 0.0
            || !(0.0..=1.0).contains(&self.nutrition)
            || !(0.0..=1.0).contains(&self.hazard_pain)
            || !(-1.0..=1.0).contains(&self.social_affinity)
        {
            return Err(PersistenceError::Contract(ScaffoldContractError::ScalarOutOfRange));
        }
        Ok(())
    }
}

impl From<WorldObject> for WorldObjectSaveState {
    fn from(value: WorldObject) -> Self {
        Self {
            schema_version: WORLD_OBJECT_SAVE_SCHEMA_VERSION,
            id: value.id,
            label: value.label,
            kind: value.kind,
            organism_id: value.organism_id,
            position: value.position,
            body_yaw: value.body_yaw,
            head_yaw: value.head_yaw,
            optical_opacity: value.optical_opacity,
            radius: value.radius,
            nutrition: value.nutrition,
            hazard_pain: value.hazard_pain,
            ingested_repair_v1: value.ingested_repair_v1,
            token_id: value.token_id,
            social_affinity: value.social_affinity,
            teacher_channel: value.teacher_channel,
            consumed: value.consumed,
            carried_by: value.carried_by,
            activity_hold: value.activity_hold,
            local_steering: value.local_steering,
            grounded_physical: value.grounded_physical,
            inspection_panel: value.inspection_panel,
            tracking_provenance: value.tracking_provenance,
            tracking_key: value.tracking_key,
        }
    }
}

impl From<WorldObjectSaveState> for WorldObject {
    fn from(value: WorldObjectSaveState) -> Self {
        Self {
            id: value.id,
            label: value.label,
            kind: value.kind,
            organism_id: value.organism_id,
            position: value.position,
            body_yaw: value.body_yaw,
            head_yaw: value.head_yaw,
            optical_opacity: value.optical_opacity,
            radius: value.radius,
            nutrition: value.nutrition,
            hazard_pain: value.hazard_pain,
            ingested_repair_v1: value.ingested_repair_v1,
            token_id: value.token_id,
            social_affinity: value.social_affinity,
            teacher_channel: value.teacher_channel,
            consumed: value.consumed,
            carried_by: value.carried_by,
            activity_hold: value.activity_hold,
            local_steering: value.local_steering,
            grounded_physical: value.grounded_physical,
            inspection_panel: value.inspection_panel,
            tracking_provenance: value.tracking_provenance,
            tracking_key: value.tracking_key,
        }
    }
}

fn food_repair_is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn require_asset_reference(assets: &AssetManifest, asset_id: &str) -> Result<(), PersistenceError> {
    if assets.contains_asset(asset_id) {
        Ok(())
    } else {
        Err(PersistenceError::MissingAssetReference { asset_id: asset_id.to_string() })
    }
}

fn require_named_schema(
    actual_schema: &str,
    expected_schema: &'static str,
    actual_version: u16,
    expected_version: u16,
) -> Result<(), PersistenceError> {
    if actual_schema != expected_schema {
        return Err(PersistenceError::Schema { expected: expected_schema, actual: actual_schema.to_string() });
    }
    if actual_version != expected_version {
        return Err(PersistenceError::SchemaVersion {
            schema: expected_schema,
            expected: expected_version,
            actual: actual_version,
        });
    }
    Ok(())
}

fn peek_schema(text: &str, expected_schema: &'static str, expected_version: u16) -> Result<(), PersistenceError> {
    let value: serde_json::Value = serde_json::from_str(text)?;
    let actual_schema = value.get("schema").and_then(serde_json::Value::as_str).unwrap_or_default();
    let actual_version = value
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u16::try_from(value).ok())
        .unwrap_or_default();
    require_named_schema(actual_schema, expected_schema, actual_version, expected_version)
}

fn migrate_portable_save_v1_to_v2(mut value: serde_json::Value) -> Result<serde_json::Value, PersistenceError> {
    value
        .as_object_mut()
        .ok_or(PersistenceError::InvalidConfig { field: "save", message: "portable save root must be an object" })?
        .insert("schema_version".to_string(), serde_json::Value::from(2));
    Ok(value)
}

fn migrate_portable_save_v2_to_v3(mut value: serde_json::Value) -> Result<serde_json::Value, PersistenceError> {
    fn contains_legacy_lobe_name(value: &serde_json::Value) -> bool {
        const LEGACY_NAMES: [&str; 17] = [
            "SensoryGrounding",
            "MetabolicDrive",
            "AuditorySpeech",
            "GlyphVision",
            "LexiconConcept",
            "CoreAssociation",
            "EpisodicMemory",
            "WorkingMemory",
            "MotorArbitration",
            "HomeostaticRegulation",
            "LanguageExpansion",
            "MathQuantity",
            "NarrativeHistory",
            "SocialReasoning",
            "SelfCriticUncertainty",
            "PlanningDream",
            "SpeechWritingMotor",
        ];
        match value {
            serde_json::Value::String(value) => LEGACY_NAMES.contains(&value.as_str()),
            serde_json::Value::Array(values) => values.iter().any(contains_legacy_lobe_name),
            serde_json::Value::Object(values) => values.values().any(contains_legacy_lobe_name),
            _ => false,
        }
    }
    if contains_legacy_lobe_name(&value) {
        return Err(ArchitectureMigrationError::LearnedTopologyRemapRequired.into());
    }
    let creature_count = value.get("creatures").and_then(serde_json::Value::as_array).map_or(0, Vec::len);
    let records = value.pointer("/world/organism_records").and_then(serde_json::Value::as_array);
    if creature_count != 0 && records.is_none_or(Vec::is_empty) {
        require_complete_v3_organism_state(2, 3, false, false, false)?;
    }
    for record in records.into_iter().flatten() {
        require_complete_v3_organism_state(
            2,
            3,
            record.pointer("/genome/chemistry/graph").is_some(),
            record.get("embodiment").is_some(),
            record.get("state_graph").is_some(),
        )?;
    }
    value
        .as_object_mut()
        .ok_or(PersistenceError::InvalidConfig { field: "save", message: "portable save root must be an object" })?
        .insert("schema_version".to_string(), serde_json::Value::from(P34_SAVE_FILE_SCHEMA_VERSION));
    Ok(value)
}

fn validate_relative_path(asset_id: &str, path: &Path) -> Result<(), PersistenceError> {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return Err(PersistenceError::InvalidAssetManifest {
            asset_id: asset_id.to_string(),
            message: "path must be non-empty and relative",
        });
    }
    for component in path.components() {
        match component {
            Component::Normal(_) => {}
            _ => {
                return Err(PersistenceError::InvalidAssetManifest {
                    asset_id: asset_id.to_string(),
                    message: "path may not contain parent/current/root prefixes",
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod terrain_persistence_tests {
    use super::*;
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
        // Scenario agents without full organism records normalize the legacy
        // organism allocator during save. Start from that canonical baseline.
        world = HeadlessWorld::from_save_state(&world.save_state()).unwrap();
        let saved = world.save_state();
        let mut decoded: WorldSaveState = serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
        let mut restored = decoded.restore().unwrap();
        assert_eq!(restored.terrain_binding(), world.terrain_binding());
        assert_eq!(restored.save_state(), HeadlessWorld::from_save_state(&decoded).unwrap().save_state());
        assert_eq!(restored.terrain().unwrap().surface().data(), data);
        assert_eq!(restored.terrain().unwrap().limits(), limits);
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
        let start = Vec3f::new(1004.0, 7.4, 2001.0);
        assert!(restored.terrain().unwrap().resolve_move(start, Vec3f::new(1006.0, 0.0, 2001.0)).is_none());
        decoded.terrain_state.as_mut().unwrap().data.heights[0] += 1.0;
        assert!(decoded.restore().is_err());
        decoded.terrain = None;
        assert!(decoded.restore().is_err());
    }
    #[test]
    fn island_binding_roundtrips_and_rejects_incompatible_geometry() {
        let mut world = crate::HeadlessScenarioBuilder::new(71).build().unwrap();
        world.enable_island_for_new_game().unwrap();
        let saved = world.save_state();
        let mut restored: WorldSaveState = serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
        assert_eq!(restored.restore().unwrap().terrain_binding(), world.terrain_binding());
        let mut missing_state = restored.clone();
        missing_state.terrain_state = None;
        assert!(missing_state.restore().is_err());
        let mut obsolete_binding = restored.clone();
        obsolete_binding.terrain.as_mut().unwrap().version = 1;
        assert!(obsolete_binding.restore().is_err());
        let mut missing_data = serde_json::to_value(&restored).unwrap();
        missing_data["terrain_state"]["data"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<WorldSaveState>(missing_data).is_err());
        restored.terrain.as_mut().unwrap().digest ^= 1;
        assert!(restored.restore().is_err());
    }
    #[test]
    fn player_carry_save_roundtrip_validates_the_release_surface() {
        let mut world =
            crate::HeadlessScenarioBuilder::new(93026).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        world.enable_terrain_for_new_game(crate::island_terrain(), Vec3f::new(80.0, 0.0, 250.0)).unwrap();
        let id = world.entity_id("walker").unwrap();
        let original = world.entity(id).unwrap().position;
        world.begin_player_hold(id).unwrap();
        let saved = world.save_state();
        let mut decoded: WorldSaveState = serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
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
    #[test]
    fn last_player_gift_roundtrips_validates_integrity_and_supports_prior_saves() {
        let config = crate::CanonicalNewGameConfig::phase3(93027, 1).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        world.enable_island_v2_for_new_game().unwrap();
        // Native island food sources must never claim player gift provenance.
        assert_eq!(world.last_player_gift(), None);
        let baseline_json = serde_json::to_value(world.save_state()).unwrap();
        assert!(baseline_json.get("last_player_gift").is_none());

        let resident = OrganismId(1);
        let agent = world.organism_registry().get(resident).unwrap().world_entity_id();
        let at = world.entity(agent).unwrap().position;
        let food = world.spawn_player_food(at, crate::FoodVariety::HoneyMelon).unwrap();
        assert_eq!(world.last_player_gift(), Some(food));
        let food_saved = world.save_state();
        let food_decoded: WorldSaveState = serde_json::from_slice(&serde_json::to_vec(&food_saved).unwrap()).unwrap();
        let food_restored = food_decoded.restore().unwrap();
        assert_eq!(food_restored.last_player_gift(), Some(food));
        assert_eq!(food_restored.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());

        let ball = world.offer_player_play(resident).unwrap();
        let station = world.entity_id("player-activity-toy").unwrap();
        assert_eq!(world.last_player_gift(), Some(ball));
        let ball_digest = world.canonical_signature_digest().unwrap();
        assert_ne!(ball_digest, food_restored.canonical_signature_digest().unwrap());
        let ball_saved = world.save_state();
        let ball_decoded: WorldSaveState = serde_json::from_slice(&serde_json::to_vec(&ball_saved).unwrap()).unwrap();
        let mut restored = ball_decoded.restore().unwrap();
        assert_eq!(restored.last_player_gift(), Some(ball));
        assert_eq!(restored.canonical_signature_digest().unwrap(), ball_digest);

        // Stowing the gifted ball keeps exact provenance across save/reload.
        restored.begin_player_hold(ball).unwrap();
        restored.store_held_item(ball).unwrap();
        assert_eq!(restored.last_player_gift(), Some(ball));
        let stowed_saved = restored.save_state();
        let stowed_decoded: WorldSaveState =
            serde_json::from_slice(&serde_json::to_vec(&stowed_saved).unwrap()).unwrap();
        let stowed_restored = stowed_decoded.restore().unwrap();
        assert_eq!(stowed_restored.last_player_gift(), Some(ball));
        assert_eq!(
            stowed_restored.canonical_signature_digest().unwrap(),
            restored.canonical_signature_digest().unwrap()
        );

        // Removing a gifted object preserves the historical ID so reopen does not
        // fall back to an older gift, and passes save/load validation.
        let mut removed_world = world.clone();
        removed_world.editor_remove_object(ball).unwrap();
        assert_eq!(removed_world.last_player_gift(), Some(ball));
        let removed_saved = removed_world.save_state();
        let removed_decoded: WorldSaveState =
            serde_json::from_slice(&serde_json::to_vec(&removed_saved).unwrap()).unwrap();
        let removed_restored = removed_decoded.restore().unwrap();
        assert_eq!(removed_restored.last_player_gift(), Some(ball));
        assert_eq!(
            removed_restored.canonical_signature_digest().unwrap(),
            removed_world.canonical_signature_digest().unwrap()
        );

        // Prior saves without last_player_gift deserialize cleanly as None.
        let mut prior = serde_json::to_value(&ball_saved).unwrap();
        assert!(prior.as_object_mut().unwrap().remove("last_player_gift").is_some());
        let prior_state: WorldSaveState = serde_json::from_value(prior).unwrap();
        assert_eq!(prior_state.last_player_gift, None);
        assert_eq!(prior_state.restore().unwrap().last_player_gift(), None);

        // Active rolling ball via Care Dock nudge persists across save/reload, while
        // ordinary physical throws/rolls (`roll_player_toy`) never overwrite provenance.
        let mut rolling_world = world.clone();
        let placed_food = rolling_world.spawn_player_food(at, crate::FoodVariety::HoneyMelon).unwrap();
        assert_eq!(rolling_world.last_player_gift(), Some(placed_food));
        rolling_world.roll_player_toy(ball, [1.0, 0.0]).unwrap();
        assert_eq!(rolling_world.last_player_gift(), Some(placed_food));
        assert!(rolling_world.nudge_player_ball(placed_food, [1.0, 0.0]).is_err());
        assert_eq!(rolling_world.last_player_gift(), Some(placed_food));
        rolling_world.nudge_player_ball(ball, [1.0, 0.0]).unwrap();
        assert_eq!(rolling_world.last_player_gift(), Some(ball));
        let rolling_saved = rolling_world.save_state();
        let rolling_decoded: WorldSaveState =
            serde_json::from_slice(&serde_json::to_vec(&rolling_saved).unwrap()).unwrap();
        rolling_decoded.validate().unwrap();
        let rolling_restored = rolling_decoded.restore().unwrap();
        assert_eq!(rolling_restored.last_player_gift(), Some(ball));
        assert_eq!(
            rolling_restored.canonical_signature_digest().unwrap(),
            rolling_world.canonical_signature_digest().unwrap()
        );

        // Eaten/consumed food keeps valid save provenance across both validation paths.
        let mut eaten_world = world.clone();
        let eaten_food = eaten_world.spawn_player_food(at, crate::FoodVariety::SunFig).unwrap();
        let eat = crate::HeadlessWorldCommand::eat(resident, eaten_food).unwrap();
        eaten_world.apply_command(&eat).unwrap();
        assert!(eaten_world.entity(eaten_food).unwrap().consumed);
        let eaten_decoded: WorldSaveState =
            serde_json::from_slice(&serde_json::to_vec(&eaten_world.save_state()).unwrap()).unwrap();
        eaten_decoded.validate().unwrap();
        let eaten_restored = eaten_decoded.restore().unwrap();
        assert_eq!(eaten_restored.last_player_gift(), Some(eaten_food));

        // A retired/consumed ball must never invalidate an otherwise valid save.
        let mut retired_ball = ball_decoded.clone();
        retired_ball.objects.iter_mut().find(|o| o.id == ball).unwrap().consumed = true;
        retired_ball.validate().unwrap();
        assert_eq!(HeadlessWorld::from_save_state(&retired_ball).unwrap().last_player_gift(), Some(ball));

        // Integrity checks reject sentinel, out-of-range, non-gift, and satchel token IDs.
        for bad_id in
            [WorldEntityId(0), WorldEntityId(ball_decoded.next_entity_id), WorldEntityId(999_999), agent, station]
        {
            let mut bad = ball_decoded.clone();
            bad.last_player_gift = Some(bad_id);
            assert!(bad.validate().is_err(), "expected validate rejection for {bad_id:?}");
            assert!(HeadlessWorld::from_save_state(&bad).is_err(), "expected restore rejection for {bad_id:?}");
        }

        let mut token_satchel = world.clone();
        let token = token_satchel
            .editor_spawn_object(crate::WorldEditorSpawnSpec {
                label: "test-satchel-token".into(),
                kind: WorldObjectKind::Token,
                organism_id: None,
                position: at,
                nutrition: 0.0,
                hazard_pain: 0.0,
                radius: 0.3,
                token_id: Some(7),
            })
            .unwrap();
        token_satchel.begin_player_hold(token).unwrap();
        token_satchel.store_held_item(token).unwrap();
        let mut bad_satchel_token = token_satchel.save_state();
        bad_satchel_token.last_player_gift = Some(token);
        assert!(bad_satchel_token.validate().is_err());
        assert!(HeadlessWorld::from_save_state(&bad_satchel_token).is_err());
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
            asset_id: id.to_string(),
            kind: AssetKind::Other,
            relative_path: rel.to_string(),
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
            asset_id: "optional-absent".to_string(),
            kind: AssetKind::Other,
            relative_path: "bank/optional-missing.json".to_string(),
            digest: PortableAssetDigest::for_bytes(b"{}"),
            presence: AssetPresence::Optional,
            schema_version: 1,
            size_bytes: Some(2),
            provenance: None,
        });
        manifest.validate_with_root(root).unwrap();
        manifest.validate_entries_parallel(root, 4).unwrap();

        // An earlier duplicate ID beats a later missing required file.
        let mut dup_before_missing = manifest.clone();
        dup_before_missing.entries[3].asset_id = dup_before_missing.entries[1].asset_id.clone();
        dup_before_missing.entries[12].relative_path = "bank/does-not-exist.json".to_string();
        assert!(matches!(
            dup_before_missing.validate_entries_parallel(root, 4),
            Err(PersistenceError::InvalidAssetManifest { ref asset_id, message: "duplicate asset id" })
                if asset_id == "asset-01"
        ));

        // An earlier digest mismatch beats both a later missing file and a later duplicate ID.
        let mut digest_before_dup = manifest.clone();
        digest_before_dup.entries[2].digest = PortableAssetDigest::for_bytes(b"different");
        digest_before_dup.entries[6].asset_id = digest_before_dup.entries[0].asset_id.clone();
        digest_before_dup.entries[10].relative_path = "bank/missing.json".to_string();
        assert!(matches!(
            digest_before_dup.validate_entries_parallel(root, 4),
            Err(PersistenceError::DigestMismatch { ref asset_id, .. }) if asset_id == "asset-02"
        ));

        // Same-index entry error beats duplicate ID at the same index (matching sequential check order).
        let mut same_index_missing_and_dup = manifest.clone();
        same_index_missing_and_dup.entries[3].asset_id = same_index_missing_and_dup.entries[1].asset_id.clone();
        same_index_missing_and_dup.entries[3].relative_path = "bank/same-index-missing.json".to_string();
        assert!(matches!(
            same_index_missing_and_dup.validate_entries_parallel(root, 4),
            Err(PersistenceError::MissingRequiredAsset { ref asset_id, .. }) if asset_id == "asset-01"
        ));

        // A required missing asset still fails with MissingRequiredAsset.
        let mut required_missing = manifest;
        required_missing.entries[11].relative_path = "bank/missing-required.json".to_string();
        assert!(matches!(
            required_missing.validate_entries_parallel(root, 4),
            Err(PersistenceError::MissingRequiredAsset { ref asset_id, .. }) if asset_id == "asset-11"
        ));
    }

    #[test]
    fn in_memory_save_validation_and_into_migrations_preserve_contract() {
        let world = crate::HeadlessScenarioBuilder::new(91).food("berry", Vec3f::ZERO, 0.5).build().unwrap();
        let save = PortableSaveFile::from_headless_world(
            "save-91",
            &world,
            RuntimeConfig::deterministic_default(91, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        let cloned = save.with_migrated_voxel_backend(PersistentVoxelProfileId::Balanced1080p).unwrap();
        let moved = save.clone().into_migrated_voxel_backend(PersistentVoxelProfileId::Balanced1080p).unwrap();
        assert_eq!(moved, cloned);
        moved.validate_in_memory_contract().unwrap();

        let valid_entry = AssetManifestEntry {
            asset_id: "asset-a".to_string(),
            kind: AssetKind::Other,
            relative_path: "bank/a.json".to_string(),
            digest: PortableAssetDigest::for_bytes(b"{}"),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(2),
            provenance: None,
        };
        let mut dup_assets = moved.clone();
        dup_assets.assets.entries = vec![valid_entry.clone(), valid_entry.clone()];
        assert!(matches!(
            dup_assets.validate_in_memory_contract(),
            Err(PersistenceError::InvalidAssetManifest { ref asset_id, message: "duplicate asset id" })
                if asset_id == "asset-a"
        ));

        let mut traversal_assets = moved.clone();
        let mut traversal = valid_entry.clone();
        traversal.relative_path = "../escape.json".to_string();
        traversal_assets.assets.entries = vec![traversal];
        assert!(matches!(
            traversal_assets.validate_in_memory_contract(),
            Err(PersistenceError::InvalidAssetManifest { ref asset_id, .. }) if asset_id == "asset-a"
        ));

        let mut bad_digest_assets = moved.clone();
        let mut bad_digest = valid_entry;
        bad_digest.digest = PortableAssetDigest("not-a-digest".to_string());
        bad_digest_assets.assets.entries = vec![bad_digest];
        assert!(matches!(
            bad_digest_assets.validate_in_memory_contract(),
            Err(PersistenceError::InvalidAssetManifest { .. })
        ));

        let mut broken = moved;
        broken.deterministic_seed = 92;
        assert!(broken.validate_in_memory_contract().is_err());
    }
}
