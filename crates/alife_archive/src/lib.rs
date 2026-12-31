//! Immutable content-addressed creature birth/life archive and lineage index.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

use alife_core::{
    ArchiveAssetKind, ArchiveAssetRef, ArchiveCheckpointDisposition, ArchiveCheckpointRef, ArchiveCheckpointRetention,
    ArchivePageRef, ArchiveRetirementReceipt, Blake3Digest, BrainCapacityClass, BrainGenome, BrainPhenotype,
    CreatureArchiveManifest, CreatureGenome, CreatureLifeArchiveRecord, ExperienceSequenceId,
    FoundationGeneticIdentity, FoundationWeightAsset, GeneticArchiveRecord, GenomeId, LineageId,
    N512FounderProjectionReceipt, OrganismId, PassiveLifeStatistics, PhenotypeHash, ScaffoldContractError,
    SensorProfile, Tick, Validate, CREATURE_ARCHIVE_SCHEMA_VERSION,
};

mod bundle;
pub use bundle::{ResolvedFounder, ResolvedFounderCohort, ResolvedGpuFounderCheckpoint, MAX_COHORT_FOUNDERS};

pub const ARCHIVE_PAGE_BYTES: usize = 65_536;
pub const DEFAULT_FULL_STATE_QUOTA_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const DEFAULT_MAX_TEMPORARY_PER_RUN: u32 = 64;
pub const DEFAULT_MAX_AUTOMATIC_PER_RUN: u32 = 24;
pub const MAX_COMPOSITE_BIRTH_BATCH_ITEMS: usize = 256;
pub const MAX_COMPOSITE_BIRTH_BATCH_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_CHECKPOINT_DECODED_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_CHECKPOINT_COMPRESSED_BYTES: u64 = 1024 * 1024 * 1024;
pub const MAX_CHECKPOINT_PAGE_COMPRESSED_BYTES: u64 = 256 * 1024;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_ASSET_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum ArchiveError {
    #[error("archive I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("archive JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("archive contract error: {0}")]
    Contract(#[from] ScaffoldContractError),
    #[error("archive integrity error: {0}")]
    Integrity(String),
}

pub(crate) fn integrity(msg: impl Into<String>) -> ArchiveError {
    ArchiveError::Integrity(msg.into())
}

pub(crate) fn digest_bytes(bytes: &[u8]) -> Blake3Digest {
    Blake3Digest::from_bytes(*blake3::hash(bytes).as_bytes())
}

fn validate_run_id(run_id: &str) -> Result<(), ArchiveError> {
    if run_id.trim().is_empty() || run_id.len() > 256 {
        return Err(integrity("archive source run ID must be non-empty and bounded"));
    }
    Ok(())
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, ArchiveError> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() > limit {
        return Err(integrity("archive file missing or exceeds byte limit"));
    }
    Ok(fs::read(path)?)
}

fn write_if_absent_verified(dest: &Path, bytes: &[u8]) -> Result<(), ArchiveError> {
    if dest.exists() {
        let existing = fs::read(dest)?;
        if existing != bytes {
            return Err(integrity("content-addressed archive collision mismatch"));
        }
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    alife_storage::write_atomic(dest, bytes)?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineageGenomeDisplayAbi {
    CanonicalV2,
}

impl LineageGenomeDisplayAbi {
    pub const fn label(self) -> &'static str {
        "Canonical v2"
    }
    pub const fn runtime_admissible(self) -> bool {
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineageLibraryConfig {
    pub root: PathBuf,
    pub full_state_quota_bytes: u64,
    pub max_temporary_per_run: u32,
    pub max_automatic_per_run: u32,
}

impl LineageLibraryConfig {
    pub fn profile_default(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            full_state_quota_bytes: DEFAULT_FULL_STATE_QUOTA_BYTES,
            max_temporary_per_run: DEFAULT_MAX_TEMPORARY_PER_RUN,
            max_automatic_per_run: DEFAULT_MAX_AUTOMATIC_PER_RUN,
        }
    }

    fn validate(&self) -> Result<(), ArchiveError> {
        if self.root.as_os_str().is_empty()
            || self.full_state_quota_bytes == 0
            || self.max_temporary_per_run == 0
            || self.max_automatic_per_run == 0
        {
            return Err(integrity("lineage library config must use nonzero bounded storage"));
        }
        Ok(())
    }
}

pub struct GeneticArchiveInput<'a> {
    pub source_run_id: &'a str,
    pub organism_id: OrganismId,
    pub birth_tick: Tick,
    pub genome: &'a BrainGenome,
    pub phenotype: &'a BrainPhenotype,
    pub foundation_asset_bytes: Option<&'a [u8]>,
}

#[derive(Debug, Clone, Copy)]
pub struct CompositeGeneticArchiveBatchInput<'a> {
    pub source_run_id: &'a str,
    pub organism_id: OrganismId,
    pub genome_id: GenomeId,
    pub lineage_id: LineageId,
    pub birth_tick: Tick,
    pub foundation: FoundationGeneticIdentity,
    pub foundation_content_digest: Blake3Digest,
    pub sensor_profile: SensorProfile,
    pub projection_receipt: Option<&'a N512FounderProjectionReceipt>,
    pub phenotype_hash: PhenotypeHash,
    pub creature_genome: &'a CreatureGenome,
    pub phenotype: &'a BrainPhenotype,
    pub foundation_asset_bytes: &'a [u8],
}

macro_rules! def_birth_record {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            source_run_id: String,
            organism_id: OrganismId,
            genome_id: GenomeId,
            lineage_id: LineageId,
            birth_tick: Tick,
            manifest_digest: Blake3Digest,
            manifest: CreatureArchiveManifest,
        }
        impl $name {
            pub fn source_run_id(&self) -> &str {
                &self.source_run_id
            }
            pub const fn organism_id(&self) -> OrganismId {
                self.organism_id
            }
            pub const fn genome_id(&self) -> GenomeId {
                self.genome_id
            }
            pub const fn lineage_id(&self) -> LineageId {
                self.lineage_id
            }
            pub const fn birth_tick(&self) -> Tick {
                self.birth_tick
            }
            pub const fn manifest_digest(&self) -> Blake3Digest {
                self.manifest_digest
            }
            pub const fn manifest(&self) -> &CreatureArchiveManifest {
                &self.manifest
            }
        }
    };
}
def_birth_record!(PreparedCompositeBirth);
def_birth_record!(CommittedCompositeBirth);

struct StagedBlob {
    path: PathBuf,
    bytes: Vec<u8>,
}

pub struct PreparedCompositeBirthBatch {
    items: Vec<PreparedCompositeBirth>,
    blobs: Vec<StagedBlob>,
}

impl fmt::Debug for PreparedCompositeBirthBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedCompositeBirthBatch").field("items", &self.items).finish()
    }
}

impl PreparedCompositeBirthBatch {
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn items(&self) -> &[PreparedCompositeBirth] {
        &self.items
    }
    pub fn manifest_digests(&self) -> Vec<Blake3Digest> {
        self.items.iter().map(PreparedCompositeBirth::manifest_digest).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommittedCompositeBirthBatch {
    entries: Vec<CommittedCompositeBirth>,
}

impl CommittedCompositeBirthBatch {
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn entries(&self) -> &[CommittedCompositeBirth] {
        &self.entries
    }
    pub fn manifest_digests(&self) -> Vec<Blake3Digest> {
        self.entries.iter().map(CommittedCompositeBirth::manifest_digest).collect()
    }
}

pub struct LifeArchiveInput<'a> {
    pub birth_manifest_digest: Blake3Digest,
    pub death_tick: Tick,
    pub final_experience_sequence: Option<ExperienceSequenceId>,
    pub statistics_bytes: &'a [u8],
    pub learned_checkpoint_bytes: Option<&'a [u8]>,
    pub checkpoint_retention: ArchiveCheckpointRetention,
}

#[derive(Debug, Clone)]
struct IndexRow {
    digest: Blake3Digest,
    source_run_id: String,
    organism_id: u64,
    is_life: bool,
    death_tick: Option<u64>,
    checkpoint: Option<(Blake3Digest, ArchiveCheckpointRetention, u64)>,
}

pub struct LineageLibrary {
    pub(crate) config: LineageLibraryConfig,
    index: BTreeMap<Blake3Digest, IndexRow>,
}

fn validate_genetic_foundation_asset(
    phenotype: &BrainPhenotype,
    foundation_asset_bytes: Option<&[u8]>,
) -> Result<(), ArchiveError> {
    let expected = phenotype.foundation_abi().foundation_payload_digest();
    match (expected, foundation_asset_bytes) {
        (Some(digest), Some(bytes)) => {
            if FoundationWeightAsset::decode_canonical(bytes)?.digest() != digest {
                return Err(integrity("foundation asset digest does not match phenotype"));
            }
        }
        (Some(_), None) => return Err(integrity("phenotype requires its canonical foundation asset")),
        (None, Some(_)) => return Err(integrity("unexpected foundation asset for unbacked phenotype")),
        (None, None) => {}
    }
    Ok(())
}

fn index_row(digest: Blake3Digest, manifest: &CreatureArchiveManifest) -> IndexRow {
    let checkpoint = manifest.life.as_ref().and_then(|life| match &life.checkpoint {
        ArchiveCheckpointDisposition::Stored(r) => Some((r.digest, r.retention, r.total_compressed_bytes)),
        _ => None,
    });
    IndexRow {
        digest,
        source_run_id: manifest.genetic.source_run_id.clone(),
        organism_id: manifest.genetic.organism_id.raw(),
        is_life: manifest.life.is_some(),
        death_tick: manifest.life.as_ref().map(|l| l.death_tick.raw()),
        checkpoint,
    }
}

impl LineageLibrary {
    pub fn open(config: LineageLibraryConfig) -> Result<Self, ArchiveError> {
        config.validate()?;
        for dir in ["manifests", "assets", "checkpoints"] {
            fs::create_dir_all(config.root.join(dir))?;
        }
        let mut index = BTreeMap::new();
        let manifests_dir = config.root.join("manifests");
        for entry in fs::read_dir(&manifests_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let bytes = read_bounded(&path, MAX_MANIFEST_BYTES)?;
            let digest = digest_bytes(&bytes);
            if path.file_stem().and_then(|s| s.to_str()) != Some(digest.to_string().as_str()) {
                return Err(integrity("manifest filename does not match its content digest"));
            }
            let manifest: CreatureArchiveManifest = serde_json::from_slice(&bytes)?;
            manifest.validate_contract()?;
            index.insert(digest, index_row(digest, &manifest));
        }
        Ok(Self { config, index })
    }

    pub fn root(&self) -> &Path {
        &self.config.root
    }

    fn asset_path(&self, digest: Blake3Digest) -> PathBuf {
        self.config.root.join("assets").join(digest.to_string()).join("payload.bin")
    }

    fn manifest_path(&self, digest: Blake3Digest) -> PathBuf {
        self.config.root.join("manifests").join(format!("{digest}.json"))
    }

    fn write_asset(&self, kind: ArchiveAssetKind, bytes: &[u8]) -> Result<ArchiveAssetRef, ArchiveError> {
        if bytes.is_empty() || bytes.len() as u64 > MAX_ASSET_BYTES {
            return Err(integrity("archive asset is empty or exceeds size limit"));
        }
        let digest = digest_bytes(bytes);
        write_if_absent_verified(&self.asset_path(digest), bytes)?;
        Ok(ArchiveAssetRef { kind, digest, size_bytes: bytes.len() as u64 })
    }

    pub(crate) fn read_archive_asset(&self, asset: &ArchiveAssetRef) -> Result<Vec<u8>, ArchiveError> {
        asset.validate_contract()?;
        let bytes = read_bounded(&self.asset_path(asset.digest), MAX_ASSET_BYTES)?;
        if bytes.len() as u64 != asset.size_bytes || digest_bytes(&bytes) != asset.digest {
            return Err(integrity("archive asset digest or size mismatch"));
        }
        Ok(bytes)
    }

    pub fn prepare_composite_birth_batch(
        &self,
        inputs: &[CompositeGeneticArchiveBatchInput<'_>],
    ) -> Result<PreparedCompositeBirthBatch, ArchiveError> {
        if inputs.is_empty() || inputs.len() > MAX_COMPOSITE_BIRTH_BATCH_ITEMS {
            return Err(integrity("composite birth batch count out of bounds"));
        }
        let mut items = Vec::with_capacity(inputs.len());
        let mut blobs = Vec::new();
        let mut total_bytes = 0_u64;
        let mut seen = BTreeSet::new();
        for input in inputs {
            validate_run_id(input.source_run_id)?;
            input.organism_id.validate()?;
            if !seen.insert((input.source_run_id, input.organism_id.raw())) {
                return Err(integrity("duplicate organism in composite birth batch"));
            }
            if self.latest_manifest_for(input.source_run_id, input.organism_id)?.is_some() {
                return Err(integrity("organism already exists in lineage archive"));
            }
            input.creature_genome.validate_contract()?;
            let brain_genome = input.creature_genome.express()?.brain_genome;
            input
                .phenotype
                .validate_against(&BrainCapacityClass::production_for_id(input.phenotype.brain_class_id())?)?;
            validate_genetic_foundation_asset(input.phenotype, Some(input.foundation_asset_bytes))?;
            let genome_bytes = serde_json::to_vec(&brain_genome)?;
            let composite_bytes = serde_json::to_vec(input.creature_genome)?;
            let foundation_bytes = input.foundation_asset_bytes.to_vec();

            let genome_digest = digest_bytes(&genome_bytes);
            let composite_digest = digest_bytes(&composite_bytes);
            let foundation_digest = digest_bytes(&foundation_bytes);
            let (abi, lang) = (input.phenotype.foundation_abi(), input.phenotype.language_codebook());
            let manifest = CreatureArchiveManifest {
                schema_version: CREATURE_ARCHIVE_SCHEMA_VERSION,
                genetic: GeneticArchiveRecord {
                    source_run_id: input.source_run_id.to_string(),
                    organism_id: input.organism_id,
                    genome_id: input.genome_id,
                    lineage_id: Some(input.lineage_id),
                    brain_class_id: input.phenotype.brain_class_id(),
                    birth_tick: input.birth_tick,
                    sensor_profile: input.sensor_profile,
                    phenotype_hash: input.phenotype_hash,
                    foundation_id: abi.foundation_id(),
                    foundation_version: abi.foundation_version(),
                    compatibility_family_id: abi.compatibility_family_id(),
                    foundation_payload_digest: abi.foundation_payload_digest(),
                    persistent_address_map_digest: input.phenotype.persistent_address_map().digest(),
                    language_codebook_id: lang.id(),
                    language_codebook_digest: lang.canonical_digest(),
                    genome_asset: ArchiveAssetRef {
                        kind: ArchiveAssetKind::Genome,
                        digest: genome_digest,
                        size_bytes: genome_bytes.len() as u64,
                    },
                    composite_genome_asset: Some(ArchiveAssetRef {
                        kind: ArchiveAssetKind::CompositeGenome,
                        digest: composite_digest,
                        size_bytes: composite_bytes.len() as u64,
                    }),
                    foundation_asset: Some(ArchiveAssetRef {
                        kind: ArchiveAssetKind::Foundation,
                        digest: foundation_digest,
                        size_bytes: foundation_bytes.len() as u64,
                    }),
                },
                previous_manifest_digest: None,
                life: None,
            };
            manifest.validate_contract()?;
            let manifest_bytes = serde_json::to_vec(&manifest)?;
            let manifest_digest = digest_bytes(&manifest_bytes);
            for (path, bytes) in [
                (self.asset_path(genome_digest), genome_bytes),
                (self.asset_path(composite_digest), composite_bytes),
                (self.asset_path(foundation_digest), foundation_bytes),
                (self.manifest_path(manifest_digest), manifest_bytes),
            ] {
                total_bytes = total_bytes.saturating_add(bytes.len() as u64);
                if total_bytes > MAX_COMPOSITE_BIRTH_BATCH_BYTES {
                    return Err(integrity("composite birth batch exceeds byte limit"));
                }
                blobs.push(StagedBlob { path, bytes });
            }
            items.push(PreparedCompositeBirth {
                source_run_id: input.source_run_id.to_string(),
                organism_id: input.organism_id,
                genome_id: input.genome_id,
                lineage_id: input.lineage_id,
                birth_tick: input.birth_tick,
                manifest_digest,
                manifest,
            });
        }
        Ok(PreparedCompositeBirthBatch { items, blobs })
    }

    pub fn commit_composite_birth_batch(
        &mut self,
        prepared: PreparedCompositeBirthBatch,
    ) -> Result<CommittedCompositeBirthBatch, ArchiveError> {
        for blob in &prepared.blobs {
            write_if_absent_verified(&blob.path, &blob.bytes)?;
        }
        let mut entries = Vec::with_capacity(prepared.items.len());
        for item in prepared.items {
            self.index.insert(item.manifest_digest, index_row(item.manifest_digest, &item.manifest));
            entries.push(CommittedCompositeBirth {
                source_run_id: item.source_run_id,
                organism_id: item.organism_id,
                genome_id: item.genome_id,
                lineage_id: item.lineage_id,
                birth_tick: item.birth_tick,
                manifest_digest: item.manifest_digest,
                manifest: item.manifest,
            });
        }
        Ok(CommittedCompositeBirthBatch { entries })
    }

    pub fn archive_birth(&mut self, input: GeneticArchiveInput<'_>) -> Result<Blake3Digest, ArchiveError> {
        validate_run_id(input.source_run_id)?;
        input.organism_id.validate()?;
        input.genome.validate_contract()?;
        input.phenotype.validate_against(&BrainCapacityClass::production_for_id(input.genome.brain_class_id)?)?;
        validate_genetic_foundation_asset(input.phenotype, input.foundation_asset_bytes)?;
        let genome_asset = self.write_asset(ArchiveAssetKind::Genome, &serde_json::to_vec(input.genome)?)?;
        let foundation_asset =
            input.foundation_asset_bytes.map(|b| self.write_asset(ArchiveAssetKind::Foundation, b)).transpose()?;
        let (abi, lang) = (input.phenotype.foundation_abi(), input.phenotype.language_codebook());
        let manifest = CreatureArchiveManifest {
            schema_version: CREATURE_ARCHIVE_SCHEMA_VERSION,
            genetic: GeneticArchiveRecord {
                source_run_id: input.source_run_id.to_string(),
                organism_id: input.organism_id,
                genome_id: input.genome.id,
                lineage_id: input.genome.lineage_id,
                brain_class_id: input.phenotype.brain_class_id(),
                birth_tick: input.birth_tick,
                sensor_profile: input.phenotype.sensor_profile(),
                phenotype_hash: input.phenotype.phenotype_hash(),
                foundation_id: abi.foundation_id(),
                foundation_version: abi.foundation_version(),
                compatibility_family_id: abi.compatibility_family_id(),
                foundation_payload_digest: abi.foundation_payload_digest(),
                persistent_address_map_digest: input.phenotype.persistent_address_map().digest(),
                language_codebook_id: lang.id(),
                language_codebook_digest: lang.canonical_digest(),
                genome_asset,
                composite_genome_asset: None,
                foundation_asset,
            },
            previous_manifest_digest: None,
            life: None,
        };
        manifest.validate_contract()?;
        let bytes = serde_json::to_vec(&manifest)?;
        let digest = digest_bytes(&bytes);
        write_if_absent_verified(&self.manifest_path(digest), &bytes)?;
        self.index.insert(digest, index_row(digest, &manifest));
        Ok(digest)
    }

    fn store_checkpoint(
        &self,
        source_run_id: &str,
        bytes: &[u8],
        retention: ArchiveCheckpointRetention,
    ) -> Result<ArchiveCheckpointDisposition, ArchiveError> {
        if bytes.is_empty() || bytes.len() as u64 > MAX_CHECKPOINT_DECODED_BYTES {
            return Err(integrity("learned checkpoint empty or exceeds decoded byte limit"));
        }
        let run_count = self
            .index
            .values()
            .filter(|r| r.source_run_id == source_run_id && r.checkpoint.is_some_and(|(_, ret, _)| ret == retention))
            .count() as u32;
        let limit = match retention {
            ArchiveCheckpointRetention::TemporaryPeak => self.config.max_temporary_per_run,
            ArchiveCheckpointRetention::AutomaticPermanent => self.config.max_automatic_per_run,
            ArchiveCheckpointRetention::Pinned => u32::MAX,
        };
        if run_count >= limit {
            return Ok(ArchiveCheckpointDisposition::DowngradedToGeneticOnly {
                reason: "run retention quota reached".to_string(),
            });
        }
        let digest = digest_bytes(bytes);
        let mut pages = Vec::new();
        let mut compressed_pages = Vec::new();
        let mut total_compressed = 0_u64;
        for chunk in bytes.chunks(ARCHIVE_PAGE_BYTES) {
            let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
            enc.write_all(chunk)?;
            let compressed = enc.finish()?;
            if compressed.len() as u64 > MAX_CHECKPOINT_PAGE_COMPRESSED_BYTES {
                return Err(integrity("compressed checkpoint page exceeds limit"));
            }
            let page_digest = digest_bytes(&compressed);
            total_compressed = total_compressed.saturating_add(compressed.len() as u64);
            pages.push(ArchivePageRef {
                digest: page_digest,
                uncompressed_bytes: chunk.len() as u32,
                compressed_bytes: compressed.len() as u32,
            });
            compressed_pages.push((page_digest, compressed));
        }
        let used: u64 = self
            .index
            .values()
            .filter_map(|r| r.checkpoint.map(|(d, _, sz)| (d, sz)))
            .collect::<BTreeMap<_, _>>()
            .into_values()
            .sum();
        if used.saturating_add(total_compressed) > self.config.full_state_quota_bytes {
            return Ok(ArchiveCheckpointDisposition::DowngradedToGeneticOnly {
                reason: "full state quota reached".to_string(),
            });
        }
        let dir = self.config.root.join("checkpoints").join(digest.to_string());
        for (i, (page_digest, compressed)) in compressed_pages.iter().enumerate() {
            write_if_absent_verified(&dir.join(format!("{i:08}-{page_digest}.zst")), compressed)?;
        }
        let cp = ArchiveCheckpointRef {
            digest,
            retention,
            total_uncompressed_bytes: bytes.len() as u64,
            total_compressed_bytes: total_compressed,
            pages,
        };
        cp.validate_contract()?;
        Ok(ArchiveCheckpointDisposition::Stored(cp))
    }

    pub fn archive_life(&mut self, input: LifeArchiveInput<'_>) -> Result<ArchiveRetirementReceipt, ArchiveError> {
        if input.statistics_bytes.is_empty() {
            return Err(integrity("life archive requires final statistics"));
        }
        let birth = self.load_manifest(input.birth_manifest_digest)?;
        if birth.life.is_some() || birth.previous_manifest_digest.is_some() {
            return Err(integrity("life archive must extend an immutable birth manifest"));
        }
        let stats: PassiveLifeStatistics = serde_json::from_slice(input.statistics_bytes)?;
        stats.validate_contract()?;
        if stats.organism_id() != birth.genetic.organism_id || stats.death_tick() != Some(input.death_tick) {
            return Err(integrity("life statistics identity does not match the birth manifest"));
        }
        let statistics_asset = self.write_asset(ArchiveAssetKind::LifeStatistics, input.statistics_bytes)?;
        let checkpoint = match input.learned_checkpoint_bytes {
            Some(b) => self.store_checkpoint(&birth.genetic.source_run_id, b, input.checkpoint_retention)?,
            None => ArchiveCheckpointDisposition::NotSelected,
        };
        let learned_checkpoint_digest = match &checkpoint {
            ArchiveCheckpointDisposition::Stored(r) => Some(r.digest),
            _ => None,
        };
        let manifest = CreatureArchiveManifest {
            schema_version: CREATURE_ARCHIVE_SCHEMA_VERSION,
            genetic: birth.genetic,
            previous_manifest_digest: Some(input.birth_manifest_digest),
            life: Some(CreatureLifeArchiveRecord {
                death_tick: input.death_tick,
                final_experience_sequence: input.final_experience_sequence,
                statistics_asset,
                checkpoint,
            }),
        };
        manifest.validate_contract()?;
        let bytes = serde_json::to_vec(&manifest)?;
        let digest = digest_bytes(&bytes);
        write_if_absent_verified(&self.manifest_path(digest), &bytes)?;
        self.index.insert(digest, index_row(digest, &manifest));
        let receipt = ArchiveRetirementReceipt {
            organism_id: manifest.genetic.organism_id,
            committed_manifest_digest: digest,
            learned_checkpoint_digest,
            death_tick: input.death_tick,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }

    pub fn load_manifest_if_present(
        &self,
        digest: Blake3Digest,
    ) -> Result<Option<CreatureArchiveManifest>, ArchiveError> {
        self.index.contains_key(&digest).then(|| self.load_manifest(digest)).transpose()
    }

    pub fn load_manifest(&self, digest: Blake3Digest) -> Result<CreatureArchiveManifest, ArchiveError> {
        let bytes = read_bounded(&self.manifest_path(digest), MAX_MANIFEST_BYTES)?;
        if digest_bytes(&bytes) != digest {
            return Err(integrity("creature manifest digest mismatch"));
        }
        let manifest: CreatureArchiveManifest = serde_json::from_slice(&bytes)?;
        manifest.validate_contract()?;
        Ok(manifest)
    }

    pub fn read_checkpoint(&self, r: &ArchiveCheckpointRef) -> Result<Vec<u8>, ArchiveError> {
        r.validate_contract()?;
        if r.total_uncompressed_bytes > MAX_CHECKPOINT_DECODED_BYTES
            || r.total_compressed_bytes > MAX_CHECKPOINT_COMPRESSED_BYTES
        {
            return Err(integrity("checkpoint byte limit exceeded"));
        }
        let dir = self.config.root.join("checkpoints").join(r.digest.to_string());
        let mut out = Vec::with_capacity(r.total_uncompressed_bytes as usize);
        for (i, page) in r.pages.iter().enumerate() {
            let path = dir.join(format!("{i:08}-{}.zst", page.digest));
            let file = OpenOptions::new().read(true).open(&path)?;
            let mut compressed = Vec::new();
            file.take(u64::from(page.compressed_bytes).saturating_add(1)).read_to_end(&mut compressed)?;
            if compressed.len() != page.compressed_bytes as usize || digest_bytes(&compressed) != page.digest {
                return Err(integrity("learned checkpoint page digest mismatch"));
            }
            let decoder = flate2::read::DeflateDecoder::new(compressed.as_slice());
            let mut decoded = Vec::with_capacity(page.uncompressed_bytes as usize);
            decoder.take(u64::from(page.uncompressed_bytes).saturating_add(1)).read_to_end(&mut decoded)?;
            if decoded.len() != page.uncompressed_bytes as usize {
                return Err(integrity("learned checkpoint page length mismatch"));
            }
            out.extend_from_slice(&decoded);
        }
        if out.len() as u64 != r.total_uncompressed_bytes || digest_bytes(&out) != r.digest {
            return Err(integrity("learned checkpoint digest mismatch"));
        }
        Ok(out)
    }

    pub fn load_life_statistics(
        &self,
        manifest: &CreatureArchiveManifest,
    ) -> Result<PassiveLifeStatistics, ArchiveError> {
        manifest.validate_contract()?;
        let life = manifest.life.as_ref().ok_or_else(|| integrity("birth manifest has no life statistics"))?;
        let stats: PassiveLifeStatistics = serde_json::from_slice(&self.read_archive_asset(&life.statistics_asset)?)?;
        stats.validate_contract()?;
        Ok(stats)
    }

    pub fn load_brain_genome(&self, manifest: &CreatureArchiveManifest) -> Result<BrainGenome, ArchiveError> {
        manifest.validate_contract()?;
        let genome: BrainGenome = serde_json::from_slice(&self.read_archive_asset(&manifest.genetic.genome_asset)?)?;
        genome.validate_contract()?;
        if genome.id != manifest.genetic.genome_id || genome.lineage_id != manifest.genetic.lineage_id {
            return Err(integrity("genome asset identity does not match manifest"));
        }
        Ok(genome)
    }

    pub fn lineage_genome_display_abi(
        &self,
        manifest: &CreatureArchiveManifest,
    ) -> Result<LineageGenomeDisplayAbi, ArchiveError> {
        let _ = self.load_brain_genome(manifest)?;
        Ok(LineageGenomeDisplayAbi::CanonicalV2)
    }

    pub fn load_creature_genome(&self, manifest: &CreatureArchiveManifest) -> Result<CreatureGenome, ArchiveError> {
        manifest.validate_contract()?;
        let g = &manifest.genetic;
        let fref = g
            .composite_genome_asset
            .as_ref()
            .ok_or_else(|| integrity("genetic manifest has no composite creature genome"))?;
        let genome: CreatureGenome = serde_json::from_slice(&self.read_archive_asset(fref)?)?;
        genome.validate_contract()?;
        if genome.id != g.genome_id || Some(genome.lineage_id) != g.lineage_id {
            return Err(integrity("composite genome identity does not match manifest"));
        }
        Ok(genome)
    }

    pub fn life_manifest_digests(&self) -> Result<Vec<Blake3Digest>, ArchiveError> {
        let mut rows: Vec<_> = self.index.values().filter(|r| r.is_life).collect();
        rows.sort_by(|a, b| {
            (&a.source_run_id, a.organism_id, a.death_tick, a.digest).cmp(&(
                &b.source_run_id,
                b.organism_id,
                b.death_tick,
                b.digest,
            ))
        });
        Ok(rows.into_iter().map(|r| r.digest).collect())
    }

    pub fn latest_manifest_digests(&self) -> Result<Vec<Blake3Digest>, ArchiveError> {
        let mut rows: Vec<_> = self.index.values().collect();
        rows.sort_by(|a, b| {
            a.source_run_id
                .cmp(&b.source_run_id)
                .then_with(|| a.organism_id.cmp(&b.organism_id))
                .then_with(|| b.is_life.cmp(&a.is_life))
                .then_with(|| b.death_tick.cmp(&a.death_tick))
                .then_with(|| b.digest.cmp(&a.digest))
        });
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for row in rows {
            if seen.insert((&row.source_run_id, row.organism_id)) {
                out.push(row.digest);
            }
        }
        Ok(out)
    }

    pub fn manifest_count(&self) -> Result<u64, ArchiveError> {
        Ok(self.index.len() as u64)
    }

    pub fn unique_life_for(
        &self,
        source_run_id: &str,
        organism_id: OrganismId,
    ) -> Result<Option<Blake3Digest>, ArchiveError> {
        validate_run_id(source_run_id)?;
        organism_id.validate()?;
        let mut matches = self
            .index
            .values()
            .filter(|r| r.source_run_id == source_run_id && r.organism_id == organism_id.raw() && r.is_life)
            .map(|r| r.digest);
        let first = matches.next();
        if matches.next().is_some() {
            return Ok(None);
        }
        Ok(first)
    }

    pub fn latest_manifest_for(
        &self,
        source_run_id: &str,
        organism_id: OrganismId,
    ) -> Result<Option<Blake3Digest>, ArchiveError> {
        validate_run_id(source_run_id)?;
        organism_id.validate()?;
        Ok(self
            .index
            .values()
            .filter(|r| r.source_run_id == source_run_id && r.organism_id == organism_id.raw())
            .max_by(|a, b| a.is_life.cmp(&b.is_life).then_with(|| a.death_tick.cmp(&b.death_tick)).then_with(|| a.digest.cmp(&b.digest)))
            .map(|r| r.digest))
    }
}
