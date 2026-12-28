//! Profile-local immutable creature archives with a rebuildable SQLite index.

mod bundle;
mod legacy_lineage_display;

pub use bundle::{
    BundleImportReceipt, FounderBundleKind, ResolvedFounder, ResolvedFounderCohort, ResolvedGpuFounderCheckpoint,
    MAX_BUNDLE_UNCOMPRESSED_BYTES, MAX_COHORT_FOUNDERS,
};

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    fs::{self, OpenOptions},
    io::Read,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use alife_core::{
    ArchiveAssetKind, ArchiveAssetRef, ArchiveCheckpointDisposition, ArchiveCheckpointRef, ArchiveCheckpointRetention,
    ArchivePageRef, ArchiveRetirementReceipt, Blake3Digest, BrainCapacityClass, BrainGenome, BrainPhenotype,
    CreatureArchiveManifest, CreatureGenome, CreatureLifeArchiveRecord, ExperienceSequenceId,
    FoundationGeneticIdentity, FoundationWeightAsset, GeneticArchiveRecord, GenomeId, LineageId,
    N512FounderFoundationProjection, N512FounderProjectionReceipt, OrganismId, PassiveLifeStatistics,
    PhenotypeCompiler, PhenotypeHash, ScaffoldContractError, SensorProfile, Tick, Validate,
    CREATURE_ARCHIVE_SCHEMA_VERSION,
};
use rusqlite::{params, Connection, DropBehavior, ErrorCode, Transaction, TransactionBehavior};

pub const ARCHIVE_PAGE_BYTES: usize = 65_536;
pub const DEFAULT_FULL_STATE_QUOTA_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const DEFAULT_MAX_TEMPORARY_PER_RUN: u32 = 64;
pub const DEFAULT_MAX_AUTOMATIC_PER_RUN: u32 = 24;
pub const MAX_COMPOSITE_BIRTH_BATCH_ITEMS: usize = 256;
pub const MAX_COMPOSITE_BIRTH_BATCH_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_CHECKPOINT_DECODED_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_CHECKPOINT_COMPRESSED_BYTES: u64 = 1024 * 1024 * 1024;
pub const MAX_CHECKPOINT_PAGE_COMPRESSED_BYTES: u64 = 256 * 1024;

const CHECKPOINT_ZSTD_WINDOW_LOG_MAX: u32 = 21;
const COMPOSITE_BIRTH_STAGE_LEASE_FILE: &str = ".composite-birth-stage-lease";
const COMPOSITE_BIRTH_PUBLICATION_LEASE_FILE: &str = ".composite-birth-publication-lease";
const INDEX_FILE_NAME: &str = "lineage.db";
const INDEX_SIDECAR_NAMES: [&str; 3] = ["lineage.db-wal", "lineage.db-shm", "lineage.db-journal"];
const INDEX_ALL_FILE_NAMES: [&str; 4] = [INDEX_FILE_NAME, "lineage.db-wal", "lineage.db-shm", "lineage.db-journal"];
const INDEX_BUSY_TIMEOUT: Duration = Duration::from_millis(250);
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_REBUILD_MANIFEST_COUNT: usize = 262_144;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

pub(crate) fn integrity(msg: impl Into<String>) -> ArchiveError {
    ArchiveError::Integrity(msg.into())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CheckpointDecodePlan {
    pub(crate) output_capacity: usize,
    decoded_bytes: u64,
    compressed_bytes: u64,
}

#[derive(Debug)]
pub(crate) struct CheckpointDecodeBudget {
    max_decoded_work_bytes: u64,
    max_compressed_work_bytes: u64,
    decoded_work_bytes: u64,
    compressed_work_bytes: u64,
}

impl CheckpointDecodeBudget {
    pub(crate) fn new(max_decoded_work_bytes: u64, max_compressed_work_bytes: u64) -> Self {
        Self { max_decoded_work_bytes, max_compressed_work_bytes, decoded_work_bytes: 0, compressed_work_bytes: 0 }
    }

    pub(crate) fn charge(&mut self, plan: CheckpointDecodePlan) -> Result<(), ArchiveError> {
        let dec = self
            .decoded_work_bytes
            .checked_add(plan.decoded_bytes)
            .ok_or_else(|| integrity("nested checkpoint decoded work byte count overflow"))?;
        if dec > self.max_decoded_work_bytes {
            return Err(integrity("nested checkpoint decoded work limit exceeded"));
        }
        let cmp = self
            .compressed_work_bytes
            .checked_add(plan.compressed_bytes)
            .ok_or_else(|| integrity("nested checkpoint compressed work byte count overflow"))?;
        if cmp > self.max_compressed_work_bytes {
            return Err(integrity("nested checkpoint compressed work limit exceeded"));
        }
        (self.decoded_work_bytes, self.compressed_work_bytes) = (dec, cmp);
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ArchiveError {
    #[error("archive I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("archive database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("archive JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("archive contract error: {0}")]
    Contract(#[from] ScaffoldContractError),
    #[error("archive integrity error: {0}")]
    Integrity(String),
}

pub(crate) fn checkpoint_decode_plan(r: &ArchiveCheckpointRef) -> Result<CheckpointDecodePlan, ArchiveError> {
    r.validate_contract()?;
    if r.total_uncompressed_bytes > MAX_CHECKPOINT_DECODED_BYTES {
        return Err(integrity("checkpoint decoded byte limit exceeded"));
    }
    if r.total_compressed_bytes > MAX_CHECKPOINT_COMPRESSED_BYTES {
        return Err(integrity("checkpoint compressed byte limit exceeded"));
    }
    let (mut decoded_bytes, mut compressed_bytes) = (0_u64, 0_u64);
    for page in &r.pages {
        page.validate_contract()?;
        let pc = u64::from(page.compressed_bytes);
        if pc > MAX_CHECKPOINT_PAGE_COMPRESSED_BYTES {
            return Err(integrity("checkpoint page compressed byte limit exceeded"));
        }
        let _ = usize::try_from(page.uncompressed_bytes)
            .map_err(|_| integrity("checkpoint page byte count does not fit usize"))?;
        let _ = usize::try_from(page.compressed_bytes)
            .map_err(|_| integrity("checkpoint page byte count does not fit usize"))?;
        decoded_bytes = decoded_bytes
            .checked_add(u64::from(page.uncompressed_bytes))
            .ok_or_else(|| integrity("checkpoint decoded byte count overflow"))?;
        compressed_bytes =
            compressed_bytes.checked_add(pc).ok_or_else(|| integrity("checkpoint compressed byte count overflow"))?;
    }
    if decoded_bytes != r.total_uncompressed_bytes || compressed_bytes != r.total_compressed_bytes {
        return Err(integrity("checkpoint page totals do not match checkpoint reference"));
    }
    let output_capacity =
        usize::try_from(decoded_bytes).map_err(|_| integrity("checkpoint byte count does not fit usize"))?;
    Ok(CheckpointDecodePlan { output_capacity, decoded_bytes, compressed_bytes })
}

pub(crate) fn allocate_checkpoint_output(plan: CheckpointDecodePlan) -> Result<Vec<u8>, ArchiveError> {
    let mut out = Vec::new();
    out.try_reserve_exact(plan.output_capacity)
        .map_err(|e| integrity(format!("checkpoint output allocation failed: {e}")))?;
    Ok(out)
}

pub(crate) fn decode_checkpoint_page_bounded(
    compressed: &[u8],
    page: &ArchivePageRef,
) -> Result<Vec<u8>, ArchiveError> {
    page.validate_contract()?;
    let cmp_len = usize::try_from(page.compressed_bytes)
        .map_err(|_| integrity("checkpoint page byte count does not fit usize"))?;
    if u64::from(page.compressed_bytes) > MAX_CHECKPOINT_PAGE_COMPRESSED_BYTES {
        return Err(integrity("checkpoint page compressed byte limit exceeded"));
    }
    if compressed.len() != cmp_len || digest_bytes(compressed) != page.digest {
        return Err(integrity("learned checkpoint page digest mismatch"));
    }
    let uncmp_len = usize::try_from(page.uncompressed_bytes)
        .map_err(|_| integrity("checkpoint page byte count does not fit usize"))?;
    let read_limit = uncmp_len.checked_add(1).ok_or_else(|| integrity("checkpoint page byte count overflow"))?;
    let mut decoder = zstd::stream::read::Decoder::new(compressed)?;
    decoder.window_log_max(CHECKPOINT_ZSTD_WINDOW_LOG_MAX)?;
    let mut decoded = Vec::new();
    decoded.try_reserve_exact(read_limit).map_err(|e| integrity(format!("checkpoint page allocation failed: {e}")))?;
    decoder
        .by_ref()
        .take(u64::try_from(read_limit).map_err(|_| integrity("checkpoint page byte count does not fit u64"))?)
        .read_to_end(&mut decoded)?;
    if decoded.len() != uncmp_len {
        return Err(integrity("learned checkpoint page length mismatch"));
    }
    Ok(decoded)
}

fn read_checkpoint_page_bounded(path: &Path, page: &ArchivePageRef) -> Result<Vec<u8>, ArchiveError> {
    let cmp_len = usize::try_from(page.compressed_bytes)
        .map_err(|_| integrity("checkpoint page byte count does not fit usize"))?;
    if u64::from(page.compressed_bytes) > MAX_CHECKPOINT_PAGE_COMPRESSED_BYTES {
        return Err(integrity("checkpoint page compressed byte limit exceeded"));
    }
    let file = OpenOptions::new().read(true).open(path)?;
    if file.metadata()?.len() != u64::from(page.compressed_bytes) {
        return Err(integrity("learned checkpoint page digest mismatch"));
    }
    let read_limit = u64::from(page.compressed_bytes)
        .checked_add(1)
        .ok_or_else(|| integrity("checkpoint page byte count overflow"))?;
    let mut compressed = Vec::new();
    compressed
        .try_reserve_exact(cmp_len.checked_add(1).ok_or_else(|| integrity("checkpoint page byte count overflow"))?)
        .map_err(|e| integrity(format!("checkpoint page allocation failed: {e}")))?;
    file.take(read_limit).read_to_end(&mut compressed)?;
    decode_checkpoint_page_bounded(&compressed, page)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineageGenomeDisplayAbi {
    CanonicalV2,
    LegacyNano512FounderV1,
}

impl LineageGenomeDisplayAbi {
    pub const fn label(self) -> &'static str {
        match self {
            Self::CanonicalV2 => "Canonical v2",
            Self::LegacyNano512FounderV1 => "Legacy Nano512 founder v1 (display only)",
        }
    }
    pub const fn runtime_admissible(self) -> bool {
        matches!(self, Self::CanonicalV2)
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

pub struct CompositeGeneticArchiveInput<'a> {
    pub source_run_id: &'a str,
    pub organism_id: OrganismId,
    pub birth_tick: Tick,
    pub creature_genome: &'a CreatureGenome,
    pub phenotype: &'a BrainPhenotype,
    pub foundation_asset_bytes: &'a [u8],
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

pub struct PreparedCompositeBirthBatch {
    items: Vec<PreparedCompositeBirth>,
    payloads: Vec<PreparedArchivePayload>,
    observations: PreparedArchiveObservation,
    aggregate_bytes: u64,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedPayloadDestination {
    Asset(ArchiveAssetKind),
    Manifest,
}

#[derive(Debug)]
struct PreparedArchivePayload {
    digest: Blake3Digest,
    bytes: Vec<u8>,
    destinations: Vec<PreparedPayloadDestination>,
}

#[derive(Debug, Clone, PartialEq)]
struct PreparedManifestObservation {
    digest: Blake3Digest,
    manifest: CreatureArchiveManifest,
    raw_bytes: Vec<u8>,
    indexed_rows: Vec<PreparedIndexedManifestRow>,
    indexed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparedIndexedManifestRow {
    digest: Blake3Digest,
    source_run_id: String,
    organism_id: OrganismId,
    genome_id: GenomeId,
    is_life: bool,
    death_tick: Option<Tick>,
}

#[derive(Debug, PartialEq)]
struct PreparedTargetObservation {
    source_run_id: String,
    organism_id: OrganismId,
    indexed_manifests: Vec<PreparedManifestObservation>,
    final_manifest_files: Vec<PreparedManifestObservation>,
}

#[derive(Debug, PartialEq)]
struct PreparedFinalFileObservation {
    destination: PreparedPayloadDestination,
    expected_digest: Blake3Digest,
    canonical_path: PathBuf,
    existed: bool,
    observed_bytes: Vec<u8>,
    observed_digest: Option<Blake3Digest>,
    size_bytes: u64,
}

#[derive(Debug, PartialEq)]
struct PreparedArchiveObservation {
    archive_root: PathBuf,
    indexed_manifests: Vec<PreparedManifestObservation>,
    targets: Vec<PreparedTargetObservation>,
    final_files: Vec<PreparedFinalFileObservation>,
}

struct ExistingManifestFile {
    digest: Blake3Digest,
    manifest: CreatureArchiveManifest,
    raw_bytes: Vec<u8>,
}

pub struct LifeArchiveInput<'a> {
    pub birth_manifest_digest: Blake3Digest,
    pub death_tick: Tick,
    pub final_experience_sequence: Option<ExperienceSequenceId>,
    pub statistics_bytes: &'a [u8],
    pub learned_checkpoint_bytes: Option<&'a [u8]>,
    pub checkpoint_retention: ArchiveCheckpointRetention,
}

pub struct LineageLibrary {
    pub(crate) config: LineageLibraryConfig,
    connection: Connection,
    _output_budget: Option<alife_storage::OutputBudget>,
}

impl LineageLibrary {
    pub fn open(config: LineageLibraryConfig) -> Result<Self, ArchiveError> {
        config.validate()?;
        for dir in ["manifests", "assets", "checkpoints"] {
            fs::create_dir_all(config.root.join(dir))?;
        }
        let archive_root = canonical_archive_root(&config.root)?;
        let output_budget = alife_storage::budget_for(&config.root)?;
        let db = config.root.join(INDEX_FILE_NAME);
        let connection = if output_budget.is_some() {
            let mut conn = open_index_connection(&db, true)?;
            ensure_index_schema(&conn)?;
            apply_index_rebuild(&mut conn, &archive_root, true)?;
            conn
        } else {
            let checked_db = checked_archive_path(&archive_root, &archive_root.join(INDEX_FILE_NAME))?;
            for sidecar in INDEX_SIDECAR_NAMES {
                let _ = checked_archive_path(&archive_root, &archive_root.join(sidecar))?;
            }
            let verify_existing =
                if checked_db.existed { true } else { remove_index_sidecars_if_db_absent(&archive_root)? };
            match try_open_and_populate_index(&db, &archive_root, verify_existing) {
                Ok(conn) => conn,
                Err(IndexOpenAttemptError::Fatal(err)) => return Err(err),
                Err(IndexOpenAttemptError::Corrupt(_)) => {
                    remove_corrupt_index_files(&archive_root)?;
                    try_open_and_populate_index(&db, &archive_root, false).map_err(|err| match err {
                        IndexOpenAttemptError::Corrupt(inner) | IndexOpenAttemptError::Fatal(inner) => inner,
                    })?
                }
            }
        };
        Ok(Self { config, connection, _output_budget: output_budget })
    }

    pub fn root(&self) -> &Path {
        &self.config.root
    }

    pub fn archive_composite_birth(
        &mut self,
        input: CompositeGeneticArchiveInput<'_>,
    ) -> Result<Blake3Digest, ArchiveError> {
        let foundation = FoundationWeightAsset::decode_canonical(input.foundation_asset_bytes)?;
        let prepared = self.prepare_composite_birth_batch(&[CompositeGeneticArchiveBatchInput {
            source_run_id: input.source_run_id,
            organism_id: input.organism_id,
            genome_id: input.creature_genome.id,
            lineage_id: input.creature_genome.lineage_id,
            birth_tick: input.birth_tick,
            foundation: input.creature_genome.foundation,
            foundation_content_digest: foundation.digest(),
            sensor_profile: input.phenotype.sensor_profile(),
            projection_receipt: None,
            phenotype_hash: input.phenotype.phenotype_hash(),
            creature_genome: input.creature_genome,
            phenotype: input.phenotype,
            foundation_asset_bytes: input.foundation_asset_bytes,
        }])?;
        self.commit_composite_birth_batch(prepared)?
            .entries()
            .first()
            .map(CommittedCompositeBirth::manifest_digest)
            .ok_or_else(|| integrity("one-item composite birth commit returned no committed entry"))
    }

    pub fn prepare_composite_birth_batch(
        &self,
        inputs: &[CompositeGeneticArchiveBatchInput<'_>],
    ) -> Result<PreparedCompositeBirthBatch, ArchiveError> {
        if inputs.is_empty() {
            return Err(integrity("composite birth batch cannot be empty"));
        }
        if inputs.len() > MAX_COMPOSITE_BIRTH_BATCH_ITEMS {
            return Err(integrity(format!("composite birth batch exceeds {MAX_COMPOSITE_BIRTH_BATCH_ITEMS} items")));
        }
        let (mut targets_seen, mut orgs, mut genomes, mut lineages) = (
            HashSet::with_capacity(inputs.len()),
            HashSet::with_capacity(inputs.len()),
            HashSet::with_capacity(inputs.len()),
            HashSet::with_capacity(inputs.len()),
        );
        for inp in inputs {
            validate_run_id(inp.source_run_id)?;
            inp.organism_id.validate()?;
            inp.genome_id.validate()?;
            inp.lineage_id.validate()?;
            inp.foundation.validate_contract()?;
            if !targets_seen.insert((inp.source_run_id, inp.organism_id))
                || !orgs.insert(inp.organism_id)
                || !genomes.insert(inp.genome_id)
                || !lineages.insert(inp.lineage_id)
            {
                return Err(integrity("composite birth batch contains duplicate target or identity"));
            }
        }
        let (mut items, mut payloads, mut aggregate_bytes) = (Vec::with_capacity(inputs.len()), Vec::new(), 0_u64);
        for inp in inputs {
            items.push(self.prepare_composite_birth_item(inp, &mut payloads, &mut aggregate_bytes)?);
        }

        let archive_root = canonical_archive_root(&self.config.root)?;
        let indexed_by_digest = self.observe_indexed_manifests(&archive_root)?;
        let target_keys: Vec<_> = inputs.iter().map(|i| (i.source_run_id.to_string(), i.organism_id)).collect();
        let targets = collect_target_observations(
            &target_keys,
            &indexed_by_digest,
            self.scan_existing_manifest_files(&archive_root)?,
        );
        for (item, target) in items.iter().zip(&targets) {
            for obs in target.indexed_manifests.iter().chain(&target.final_manifest_files) {
                if obs.manifest.life.is_some() || obs.digest != item.manifest_digest || obs.manifest != item.manifest {
                    return Err(integrity(format!(
                        "existing archive state conflicts with composite birth target {}:{}",
                        item.source_run_id, item.organism_id.0
                    )));
                }
            }
        }
        let mut final_files = Vec::new();
        for p in &payloads {
            for &dest in &p.destinations {
                final_files.push(observe_prepared_final_file(&archive_root, dest, p.digest, &p.bytes)?);
            }
        }
        Ok(PreparedCompositeBirthBatch {
            items,
            payloads,
            aggregate_bytes,
            observations: PreparedArchiveObservation {
                archive_root,
                indexed_manifests: sorted_indexed_observations(&indexed_by_digest),
                targets,
                final_files,
            },
        })
    }

    pub fn commit_composite_birth_batch(
        &self,
        prepared: PreparedCompositeBirthBatch,
    ) -> Result<CommittedCompositeBirthBatch, ArchiveError> {
        let archive_root = canonical_archive_root(&self.config.root)?;
        validate_prepared_batch_contents(&prepared, &archive_root)?;
        let mut tx = Transaction::new_unchecked(&self.connection, TransactionBehavior::Immediate)?;
        let (mut batch_staging, mut staged, mut new_files, mut created_dirs) =
            (None::<PathBuf>, Vec::new(), Vec::new(), Vec::new());

        let op_res = (|| -> Result<(), ArchiveError> {
            self.revalidate_prepared_batch(&prepared, &archive_root)?;
            let dir = match create_batch_staging_directory(&archive_root) {
                Ok(p) => p,
                Err(BatchStagingAllocationFailure { operation, owned_path }) => {
                    batch_staging = owned_path;
                    return Err(operation);
                }
            };
            batch_staging = Some(dir.clone());
            stage_composite_payloads(&archive_root, &dir, &prepared.payloads, &mut staged)?;
            wait_for_composite_birth_lease_release(&archive_root, COMPOSITE_BIRTH_PUBLICATION_LEASE_FILE)?;
            publish_composite_payloads(&archive_root, &staged, &mut new_files, &mut created_dirs)?;
            for item in &prepared.items {
                index_composite_manifest_transaction(&tx, item.manifest_digest, &item.manifest)?;
            }
            tx.execute_batch("COMMIT")?;
            Ok(())
        })();

        if let Err(operation) = op_res {
            let rollback_err = tx.rollback().err();
            let cleanup_err = cleanup_failed_composite_batch(
                self,
                &archive_root,
                batch_staging.as_deref(),
                &staged,
                &new_files,
                &created_dirs,
            )
            .err();
            return Err(combine_composite_batch_failure(operation, rollback_err, cleanup_err));
        }
        tx.set_drop_behavior(DropBehavior::Ignore);
        drop(tx);
        if let Some(dir) = &batch_staging {
            let _ = cleanup_batch_staging_directory(&archive_root, dir, &staged);
        }
        let entries = prepared
            .items
            .into_iter()
            .map(|i| CommittedCompositeBirth {
                source_run_id: i.source_run_id,
                organism_id: i.organism_id,
                genome_id: i.genome_id,
                lineage_id: i.lineage_id,
                birth_tick: i.birth_tick,
                manifest_digest: i.manifest_digest,
                manifest: i.manifest,
            })
            .collect();
        Ok(CommittedCompositeBirthBatch { entries })
    }

    fn revalidate_prepared_batch(
        &self,
        prepared: &PreparedCompositeBirthBatch,
        archive_root: &Path,
    ) -> Result<(), ArchiveError> {
        let indexed_by_digest = self.observe_indexed_manifests(archive_root)?;
        if sorted_indexed_observations(&indexed_by_digest) != prepared.observations.indexed_manifests {
            return Err(integrity("stale prepared composite birth batch: indexed manifest rows changed"));
        }
        let target_keys: Vec<_> =
            prepared.observations.targets.iter().map(|t| (t.source_run_id.clone(), t.organism_id)).collect();
        if collect_target_observations(
            &target_keys,
            &indexed_by_digest,
            self.scan_existing_manifest_files(archive_root)?,
        ) != prepared.observations.targets
        {
            return Err(integrity("stale prepared composite birth batch: target manifest state changed"));
        }
        for obs in &prepared.observations.final_files {
            let payload = prepared
                .payloads
                .iter()
                .find(|p| p.digest == obs.expected_digest && p.destinations.contains(&obs.destination))
                .ok_or_else(|| integrity("prepared final-file observation has no owned payload"))?;
            if observe_prepared_final_file(archive_root, obs.destination, payload.digest, &payload.bytes)? != *obs {
                return Err(integrity(format!(
                    "stale prepared composite birth batch: final destination changed at {}",
                    obs.canonical_path.display()
                )));
            }
        }
        Ok(())
    }

    fn indexed_archive_digests(&self) -> Result<HashSet<Blake3Digest>, ArchiveError> {
        let digests: Vec<Blake3Digest> = {
            let mut stmt = self.connection.prepare("SELECT digest FROM manifests")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .map(|s| parse_digest_hex(&s))
                .collect::<Result<Vec<_>, _>>()?
        };
        let archive_root = canonical_archive_root(&self.config.root)?;
        let mut refs = HashSet::new();
        for d in digests {
            refs.insert(d);
            let (_, m) = self.load_manifest_with_bytes(&archive_root, d)?;
            refs.insert(m.genetic.genome_asset.digest);
            if let Some(a) = &m.genetic.composite_genome_asset {
                refs.insert(a.digest);
            }
            if let Some(a) = &m.genetic.foundation_asset {
                refs.insert(a.digest);
            }
            if let Some(l) = &m.life {
                refs.insert(l.statistics_asset.digest);
                if let ArchiveCheckpointDisposition::Stored(cp) = &l.checkpoint {
                    refs.insert(cp.digest);
                    refs.extend(cp.pages.iter().map(|p| p.digest));
                }
            }
        }
        Ok(refs)
    }

    fn prepare_composite_birth_item(
        &self,
        input: &CompositeGeneticArchiveBatchInput<'_>,
        payloads: &mut Vec<PreparedArchivePayload>,
        aggregate_bytes: &mut u64,
    ) -> Result<PreparedCompositeBirth, ArchiveError> {
        if input.foundation != input.creature_genome.foundation
            || input.genome_id != input.creature_genome.id
            || input.lineage_id != input.creature_genome.lineage_id
        {
            return Err(integrity("composite birth explicit identity does not match creature genome"));
        }
        input.creature_genome.validate_contract()?;
        let expressed = input.creature_genome.express()?;
        if expressed.brain_genome.id != input.genome_id || expressed.brain_genome.lineage_id != Some(input.lineage_id) {
            return Err(integrity("expressed brain genome identity does not match composite input"));
        }
        let capacity = BrainCapacityClass::production_for_id(input.foundation.brain_class_id)?;
        input.phenotype.validate_against(&capacity)?;
        if input.phenotype.sensor_profile() != input.sensor_profile
            || input.phenotype.phenotype_hash() != input.phenotype_hash
        {
            return Err(integrity("composite birth phenotype profile or hash does not match input"));
        }
        validate_foundation_identity(input, input.phenotype)?;
        ensure_prepared_byte_capacity(0, input.foundation_asset_bytes.len())?;
        if input.foundation_asset_bytes.is_empty() {
            return Err(integrity("composite birth foundation bytes cannot be empty"));
        }
        let foundation = FoundationWeightAsset::decode_canonical(input.foundation_asset_bytes)?;
        if foundation.encode_canonical()? != input.foundation_asset_bytes {
            return Err(integrity("composite birth foundation bytes are not canonical"));
        }
        let fm = foundation.manifest();
        if fm.foundation_id().raw() != input.foundation.foundation_id
            || fm.foundation_version().raw() != u32::from(input.foundation.version)
            || fm.compatibility_family_id().raw() != input.foundation.compatibility_family_id
        {
            return Err(integrity("composite birth foundation identity does not match bytes"));
        }
        foundation.validate_against(input.phenotype)?;
        if foundation.digest() != input.foundation_content_digest {
            return Err(integrity("composite birth semantic foundation digest does not match bytes"));
        }
        if let Some(receipt) = input.projection_receipt {
            let proj = N512FounderFoundationProjection::compile(&expressed, input.sensor_profile, &foundation)?;
            receipt.validate_against_projection(&proj)?;
            if proj.compiled_phenotype() != input.phenotype {
                return Err(integrity("composite birth projection phenotype does not match caller"));
            }
        } else {
            let dev = expressed
                .development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks)))?;
            let expected = if foundation.is_n2048_experimental_graph() {
                if capacity.id() != BrainCapacityClass::N2048_ID || fm.sensor_profile() != input.sensor_profile {
                    return Err(ScaffoldContractError::PhenotypeCompile.into());
                }
                PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
                    expressed.brain_genome.clone(),
                    dev,
                    foundation.clone(),
                )?
                .0
            } else {
                PhenotypeCompiler::compile_from_foundation_asset(
                    &expressed.brain_genome,
                    &capacity,
                    &dev,
                    input.sensor_profile,
                    &foundation,
                )?
            };
            if expected != *input.phenotype || expected.phenotype_hash() != input.phenotype_hash {
                return Err(integrity("generic composite birth phenotype does not match caller"));
            }
        }

        let genome_bytes = serde_json::to_vec(&expressed.brain_genome)?;
        let composite_bytes = serde_json::to_vec(input.creature_genome)?;
        let foundation_bytes = input.foundation_asset_bytes.to_vec();
        let make_ref = |kind, b: &[u8]| {
            Ok::<_, ArchiveError>(ArchiveAssetRef {
                kind,
                digest: digest_bytes(b),
                size_bytes: checked_byte_len(b.len())?,
            })
        };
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
                foundation_payload_digest: Some(input.foundation_content_digest),
                persistent_address_map_digest: input.phenotype.persistent_address_map().digest(),
                language_codebook_id: lang.id(),
                language_codebook_digest: lang.canonical_digest(),
                genome_asset: make_ref(ArchiveAssetKind::Genome, &genome_bytes)?,
                composite_genome_asset: Some(make_ref(ArchiveAssetKind::CompositeGenome, &composite_bytes)?),
                foundation_asset: Some(make_ref(ArchiveAssetKind::Foundation, &foundation_bytes)?),
            },
            previous_manifest_digest: None,
            life: None,
        };
        manifest.validate_contract()?;
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_digest = digest_bytes(&manifest_bytes);
        for (bytes, dest) in [
            (genome_bytes, PreparedPayloadDestination::Asset(ArchiveAssetKind::Genome)),
            (composite_bytes, PreparedPayloadDestination::Asset(ArchiveAssetKind::CompositeGenome)),
            (foundation_bytes, PreparedPayloadDestination::Asset(ArchiveAssetKind::Foundation)),
            (manifest_bytes, PreparedPayloadDestination::Manifest),
        ] {
            register_prepared_payload(payloads, bytes, dest, aggregate_bytes)?;
        }
        Ok(PreparedCompositeBirth {
            source_run_id: input.source_run_id.to_string(),
            organism_id: input.organism_id,
            genome_id: input.genome_id,
            lineage_id: input.lineage_id,
            birth_tick: input.birth_tick,
            manifest_digest,
            manifest,
        })
    }

    fn observe_indexed_manifests(
        &self,
        archive_root: &Path,
    ) -> Result<HashMap<Blake3Digest, Vec<PreparedManifestObservation>>, ArchiveError> {
        let mut stmt = self.connection.prepare(
            "SELECT digest,source_run_id,organism_id,genome_id,is_life,death_tick FROM manifests ORDER BY rowid",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, Option<String>>(5)?,
            ))
        })?;
        let mut obs = HashMap::new();
        for row in rows {
            let (digest_text, source_run_id, org_text, genome_text, is_life_raw, death_text) = row?;
            let digest = parse_digest_hex(&digest_text)?;
            if digest.to_string() != digest_text {
                return Err(integrity("archive index contains a noncanonical manifest digest"));
            }
            validate_run_id(&source_run_id)?;
            let organism_id =
                OrganismId(org_text.parse().map_err(|_| integrity("archive index contains an invalid organism id"))?);
            organism_id.validate()?;
            let genome_id =
                GenomeId(genome_text.parse().map_err(|_| integrity("archive index contains an invalid genome id"))?);
            genome_id.validate()?;
            let is_life = match is_life_raw {
                0 => false,
                1 => true,
                _ => return Err(integrity("archive index contains an invalid life flag")),
            };
            let death_tick = death_text
                .as_deref()
                .map(|t| {
                    t.parse().map(Tick::new).map_err(|_| integrity("archive index contains an invalid death tick"))
                })
                .transpose()?;
            let (raw_bytes, manifest) = self.load_manifest_with_bytes(archive_root, digest)?;
            if manifest.genetic.source_run_id != source_run_id
                || manifest.genetic.organism_id != organism_id
                || manifest.genetic.genome_id != genome_id
                || manifest.life.is_some() != is_life
                || manifest.life.as_ref().map(|l| l.death_tick) != death_tick
            {
                return Err(integrity("archive index row does not match its manifest"));
            }
            self.validate_manifest_assets(&manifest)?;
            let indexed_row =
                PreparedIndexedManifestRow { digest, source_run_id, organism_id, genome_id, is_life, death_tick };
            obs.entry(digest).or_insert_with(Vec::new).push(PreparedManifestObservation {
                digest,
                manifest,
                raw_bytes,
                indexed_rows: vec![indexed_row],
                indexed: true,
            });
        }
        Ok(obs)
    }

    fn scan_existing_manifest_files(&self, archive_root: &Path) -> Result<Vec<ExistingManifestFile>, ArchiveError> {
        let dir = checked_archive_path(archive_root, &archive_root.join("manifests"))?;
        let mut paths: Vec<_> = fs::read_dir(dir.canonical_path)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        paths.sort_by_key(|p| p.file_name().map(ToOwned::to_owned));

        let mut manifests = Vec::with_capacity(paths.len());
        for path in paths {
            let stem =
                path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| integrity("invalid manifest file name"))?;
            let digest = parse_digest_hex(stem)?;
            if digest.to_string() != stem {
                return Err(integrity("manifest path does not use canonical digest spelling"));
            }
            let checked = checked_archive_path(archive_root, &path)?;
            let bytes = read_regular_archive_file_bounded(&checked.canonical_path, MAX_MANIFEST_BYTES)?;
            if digest_bytes(&bytes) != digest {
                return Err(integrity(format!("manifest file digest mismatch at {}", path.display())));
            }
            let manifest: CreatureArchiveManifest = serde_json::from_slice(&bytes)?;
            manifest.validate_contract()?;
            validate_run_id(&manifest.genetic.source_run_id)?;
            self.validate_manifest_assets(&manifest)?;
            manifests.push(ExistingManifestFile { digest, manifest, raw_bytes: bytes });
        }
        Ok(manifests)
    }

    fn validate_manifest_assets(&self, manifest: &CreatureArchiveManifest) -> Result<(), ArchiveError> {
        let _ = self.lineage_genome_display_abi(manifest)?;
        if manifest.genetic.composite_genome_asset.is_some() {
            let _ = self.load_creature_genome(manifest)?;
        }
        if let Some(reference) = &manifest.genetic.foundation_asset {
            let bytes = self.read_archive_asset(reference)?;
            let foundation = FoundationWeightAsset::decode_canonical(&bytes)?;
            if foundation.encode_canonical()? != bytes {
                return Err(integrity("foundation asset is not in canonical form"));
            }
            let fm = foundation.manifest();
            if manifest.genetic.foundation_id != Some(fm.foundation_id())
                || manifest.genetic.foundation_version != Some(fm.foundation_version())
                || manifest.genetic.compatibility_family_id != Some(fm.compatibility_family_id())
                || manifest.genetic.foundation_payload_digest != Some(foundation.digest())
            {
                return Err(integrity("foundation asset identity does not match manifest"));
            }
        }
        if let Some(life) = &manifest.life {
            let _ = self.load_life_statistics(manifest)?;
            if let ArchiveCheckpointDisposition::Stored(cp) = &life.checkpoint {
                let _ = self.read_checkpoint(cp)?;
            }
        }
        Ok(())
    }

    pub(crate) fn read_archive_asset(&self, r: &ArchiveAssetRef) -> Result<Vec<u8>, ArchiveError> {
        r.validate_contract()?;
        let root = canonical_archive_root(&self.config.root)?;
        let path = root.join("assets").join(r.digest.to_string()).join("payload.bin");
        let bytes = fs::read(&checked_archive_path(&root, &path)?.canonical_path)?;
        if checked_byte_len(bytes.len())? != r.size_bytes || digest_bytes(&bytes) != r.digest {
            return Err(integrity(format!("archive asset digest mismatch at {}", path.display())));
        }
        Ok(bytes)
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
        let digest = self.write_manifest(&manifest)?;
        self.index_manifest(digest, &manifest)?;
        Ok(digest)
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
        let digest = self.write_manifest(&manifest)?;
        self.index_manifest(digest, &manifest)?;
        let receipt = ArchiveRetirementReceipt {
            organism_id: manifest.genetic.organism_id,
            committed_manifest_digest: digest,
            learned_checkpoint_digest,
            death_tick: input.death_tick,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }

    /// A portable save may be opened without its original archive. A present
    /// entry must still pass all content and asset checks, even after a rewind.
    pub fn load_manifest_if_present(
        &self,
        digest: Blake3Digest,
    ) -> Result<Option<CreatureArchiveManifest>, ArchiveError> {
        let indexed: bool = self.connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM manifests WHERE digest=?1)",
            [digest.to_string()],
            |row| row.get(0),
        )?;
        indexed.then(|| self.load_manifest(digest)).transpose()
    }

    pub fn load_manifest(&self, digest: Blake3Digest) -> Result<CreatureArchiveManifest, ArchiveError> {
        let (_, manifest) = self.load_manifest_with_bytes(&canonical_archive_root(&self.config.root)?, digest)?;
        self.validate_manifest_assets(&manifest)?;
        Ok(manifest)
    }

    fn load_manifest_with_bytes(
        &self,
        archive_root: &Path,
        digest: Blake3Digest,
    ) -> Result<(Vec<u8>, CreatureArchiveManifest), ArchiveError> {
        let path = archive_root.join("manifests").join(format!("{digest}.json"));
        let checked = checked_archive_path(archive_root, &path)?;
        let bytes = read_regular_archive_file_bounded(&checked.canonical_path, MAX_MANIFEST_BYTES)?;
        if digest_bytes(&bytes) != digest {
            return Err(integrity("creature manifest digest mismatch"));
        }
        let manifest: CreatureArchiveManifest = serde_json::from_slice(&bytes)?;
        manifest.validate_contract()?;
        Ok((bytes, manifest))
    }

    pub fn read_checkpoint(&self, r: &ArchiveCheckpointRef) -> Result<Vec<u8>, ArchiveError> {
        let plan = checkpoint_decode_plan(r)?;
        let archive_root = canonical_archive_root(&self.config.root)?;
        let root = archive_root.join("checkpoints").join(r.digest.to_string());
        let mut out = allocate_checkpoint_output(plan)?;
        for (i, page) in r.pages.iter().enumerate() {
            let path = root.join(format!("{i:08}-{}.zst", page.digest));
            let checked = checked_archive_path(&archive_root, &path)?;
            out.extend_from_slice(&read_checkpoint_page_bounded(&checked.canonical_path, page)?);
        }
        if out.len() != plan.output_capacity || digest_bytes(&out) != r.digest {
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
        if life.statistics_asset.kind != ArchiveAssetKind::LifeStatistics {
            return Err(integrity("life manifest references the wrong asset kind"));
        }
        let stats: PassiveLifeStatistics = serde_json::from_slice(&self.read_archive_asset(&life.statistics_asset)?)?;
        stats.validate_contract()?;
        if stats.organism_id() != manifest.genetic.organism_id || stats.death_tick() != Some(life.death_tick) {
            return Err(integrity("life statistics identity does not match manifest"));
        }
        Ok(stats)
    }

    pub fn load_brain_genome(&self, manifest: &CreatureArchiveManifest) -> Result<BrainGenome, ArchiveError> {
        manifest.validate_contract()?;
        if manifest.genetic.genome_asset.kind != ArchiveAssetKind::Genome {
            return Err(integrity("genetic manifest references the wrong asset kind"));
        }
        let bytes = self.read_archive_asset(&manifest.genetic.genome_asset)?;
        let ver = lineage_genome_schema_version(&bytes)?;
        if ver != BrainGenome::SCHEMA_VERSION {
            return Err(integrity(format!(
                "lineage genome schema {ver} is display-only and cannot be admitted as canonical v2 schema {}",
                BrainGenome::SCHEMA_VERSION
            )));
        }
        let genome: BrainGenome = serde_json::from_slice(&bytes)?;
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
        manifest.validate_contract()?;
        if manifest.genetic.genome_asset.kind != ArchiveAssetKind::Genome {
            return Err(integrity("genetic manifest references the wrong asset kind"));
        }
        let bytes = self.read_archive_asset(&manifest.genetic.genome_asset)?;
        match lineage_genome_schema_version(&bytes)? {
            v if v == BrainGenome::SCHEMA_VERSION => {
                let _ = self.load_brain_genome(manifest)?;
                Ok(LineageGenomeDisplayAbi::CanonicalV2)
            }
            1 => {
                self.validate_legacy_nano512_founder_display(manifest, &bytes)?;
                Ok(LineageGenomeDisplayAbi::LegacyNano512FounderV1)
            }
            v => Err(integrity(format!("unsupported lineage genome display schema {v}"))),
        }
    }

    fn validate_legacy_nano512_founder_display(
        &self,
        manifest: &CreatureArchiveManifest,
        genome_bytes: &[u8],
    ) -> Result<(), ArchiveError> {
        let g = &manifest.genetic;
        if g.brain_class_id != BrainCapacityClass::N512_ID || g.composite_genome_asset.is_some() {
            return Err(integrity("legacy lineage display requires a genetic-only Nano512 founder"));
        }
        let fref = g
            .foundation_asset
            .as_ref()
            .ok_or_else(|| integrity("legacy Nano512 lineage display requires an exact foundation asset"))?;
        if fref.kind != ArchiveAssetKind::Foundation {
            return Err(integrity("legacy Nano512 lineage display foundation has the wrong asset kind"));
        }
        let expected = FoundationWeightAsset::builtin_nano512_v1(g.sensor_profile)?;
        let em = expected.manifest();
        if self.read_archive_asset(fref)? != expected.encode_canonical()?
            || g.foundation_id != Some(em.foundation_id())
            || g.foundation_version != Some(em.foundation_version())
            || g.compatibility_family_id != Some(em.compatibility_family_id())
            || g.foundation_payload_digest != Some(expected.digest())
        {
            return Err(integrity("legacy Nano512 lineage display provenance does not match the exact builtin asset"));
        }
        legacy_lineage_display::validate_legacy_nano512_genome_v1(
            genome_bytes,
            g.genome_id.raw(),
            g.brain_class_id.raw(),
            g.lineage_id.map(LineageId::raw),
        )
        .map_err(ArchiveError::Integrity)
    }

    pub fn load_creature_genome(&self, manifest: &CreatureArchiveManifest) -> Result<CreatureGenome, ArchiveError> {
        manifest.validate_contract()?;
        let g = &manifest.genetic;
        let fref = g
            .composite_genome_asset
            .as_ref()
            .ok_or_else(|| integrity("genetic manifest has no composite creature genome"))?;
        if fref.kind != ArchiveAssetKind::CompositeGenome {
            return Err(integrity("composite genetic manifest references the wrong asset kind"));
        }
        let genome: CreatureGenome = serde_json::from_slice(&self.read_archive_asset(fref)?)?;
        genome.validate_contract()?;
        if genome.id != g.genome_id
            || Some(genome.lineage_id) != g.lineage_id
            || genome.foundation.foundation_id != g.foundation_id.map_or(0, alife_core::FoundationId::raw)
            || u32::from(genome.foundation.version)
                != g.foundation_version.map_or(0, alife_core::FoundationVersion::raw)
            || genome.foundation.compatibility_family_id
                != g.compatibility_family_id.map_or(0, alife_core::FoundationCompatibilityFamilyId::raw)
        {
            return Err(integrity("composite genome identity does not match manifest"));
        }
        Ok(genome)
    }

    pub fn life_manifest_digests(&self) -> Result<Vec<Blake3Digest>, ArchiveError> {
        let mut stmt = self.connection.prepare(
            "SELECT digest FROM manifests WHERE is_life=1 ORDER BY source_run_id,length(organism_id),organism_id,length(death_tick),death_tick,digest",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        rows.map(|r| parse_digest_hex(&r?)).collect()
    }

    pub fn latest_manifest_digests(&self) -> Result<Vec<Blake3Digest>, ArchiveError> {
        let mut stmt = self.connection.prepare(
            "SELECT digest,source_run_id,organism_id FROM manifests \
             ORDER BY source_run_id,length(organism_id),organism_id,is_life DESC,length(COALESCE(death_tick,'')) DESC,death_tick DESC,digest DESC",
        )?;
        let rows =
            stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
        let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
        for row in rows {
            let (d, run, org) = row?;
            if seen.insert((run, org)) {
                out.push(parse_digest_hex(&d)?);
            }
        }
        Ok(out)
    }

    pub fn rebuild_index(&mut self) -> Result<(), ArchiveError> {
        let archive_root = canonical_archive_root(&self.config.root)?;
        apply_index_rebuild(&mut self.connection, &archive_root, false)
    }

    pub fn manifest_count(&self) -> Result<u64, ArchiveError> {
        Ok(self.connection.query_row("SELECT COUNT(*) FROM manifests", [], |r| r.get(0))?)
    }

    /// Pre-link memorials may only resolve an unambiguous life within a run.
    pub fn unique_life_for(
        &self,
        source_run_id: &str,
        organism_id: OrganismId,
    ) -> Result<Option<Blake3Digest>, ArchiveError> {
        validate_run_id(source_run_id)?;
        organism_id.validate()?;
        let mut stmt = self
            .connection
            .prepare("SELECT digest FROM manifests WHERE source_run_id=?1 AND organism_id=?2 AND is_life=1 LIMIT 2")?;
        let mut rows = stmt.query(params![source_run_id, organism_id.raw().to_string()])?;
        let first = rows.next()?.map(|row| row.get::<_, String>(0)).transpose()?;
        if rows.next()?.is_some() {
            return Ok(None);
        }
        first.map(|s| parse_digest_hex(&s)).transpose()
    }

    pub fn latest_manifest_for(
        &self,
        source_run_id: &str,
        organism_id: OrganismId,
    ) -> Result<Option<Blake3Digest>, ArchiveError> {
        validate_run_id(source_run_id)?;
        organism_id.validate()?;
        let mut stmt = self.connection.prepare(
            "SELECT digest FROM manifests WHERE source_run_id=?1 AND organism_id=?2 \
             ORDER BY is_life DESC,length(COALESCE(death_tick,'')) DESC,death_tick DESC,digest DESC LIMIT 1",
        )?;
        let mut rows = stmt.query(params![source_run_id, organism_id.raw().to_string()])?;
        rows.next()?.map(|r| parse_digest_hex(&r.get::<_, String>(0)?)).transpose()
    }

    fn write_asset(&self, kind: ArchiveAssetKind, bytes: &[u8]) -> Result<ArchiveAssetRef, ArchiveError> {
        if bytes.is_empty() {
            return Err(integrity("archive assets cannot be empty"));
        }
        let digest = digest_bytes(bytes);
        let root = canonical_archive_root(&self.config.root)?;
        let dest = root.join("assets").join(digest.to_string()).join("payload.bin");
        write_archive_content_addressed(&root, &root.join("staging"), &dest, bytes)?;
        Ok(ArchiveAssetRef { kind, digest, size_bytes: bytes.len() as u64 })
    }

    fn write_manifest(&self, manifest: &CreatureArchiveManifest) -> Result<Blake3Digest, ArchiveError> {
        let bytes = serde_json::to_vec(manifest)?;
        let digest = digest_bytes(&bytes);
        let root = canonical_archive_root(&self.config.root)?;
        let dest = root.join("manifests").join(format!("{digest}.json"));
        write_archive_content_addressed(&root, &root.join("staging"), &dest, &bytes)?;
        Ok(digest)
    }

    fn store_checkpoint(
        &self,
        source_run_id: &str,
        bytes: &[u8],
        retention: ArchiveCheckpointRetention,
    ) -> Result<ArchiveCheckpointDisposition, ArchiveError> {
        if bytes.is_empty() {
            return Err(integrity("learned checkpoint cannot be empty"));
        }
        let total_uncompressed_bytes = checked_byte_len(bytes.len())?;
        if total_uncompressed_bytes > MAX_CHECKPOINT_DECODED_BYTES {
            return Err(integrity("checkpoint decoded byte limit exceeded"));
        }
        let limit = match retention {
            ArchiveCheckpointRetention::TemporaryPeak => Some(self.config.max_temporary_per_run),
            ArchiveCheckpointRetention::AutomaticPermanent => Some(self.config.max_automatic_per_run),
            ArchiveCheckpointRetention::Pinned => None,
        };
        if let Some(limit) = limit {
            let count: u32 = self.connection.query_row(
                "SELECT COUNT(*) FROM checkpoint_manifests WHERE source_run_id=?1 AND retention=?2",
                params![source_run_id, retention_slug(retention)],
                |r| r.get(0),
            )?;
            if count >= limit {
                return Ok(ArchiveCheckpointDisposition::DowngradedToGeneticOnly {
                    reason: format!("{} checkpoint limit reached", retention_slug(retention)),
                });
            }
        }
        let (mut compressed_pages, mut page_refs) = (Vec::new(), Vec::new());
        for page in bytes.chunks(ARCHIVE_PAGE_BYTES) {
            let compressed = zstd::stream::encode_all(page, 3)?;
            page_refs.push(ArchivePageRef {
                digest: digest_bytes(&compressed),
                compressed_bytes: u32::try_from(compressed.len())
                    .map_err(|_| integrity("checkpoint page byte count does not fit u32"))?,
                uncompressed_bytes: u32::try_from(page.len())
                    .map_err(|_| integrity("checkpoint page byte count does not fit u32"))?,
            });
            compressed_pages.push(compressed);
        }
        let total_compressed_bytes = page_refs.iter().try_fold(0_u64, |t, p| {
            t.checked_add(u64::from(p.compressed_bytes))
                .ok_or_else(|| integrity("checkpoint compressed byte count overflow"))
        })?;
        let digest = digest_bytes(bytes);
        let reference = ArchiveCheckpointRef {
            digest,
            retention,
            total_uncompressed_bytes,
            total_compressed_bytes,
            pages: page_refs,
        };
        checkpoint_decode_plan(&reference)?;
        let dest = self.config.root.join("checkpoints").join(digest.to_string());
        if retention != ArchiveCheckpointRetention::Pinned {
            let used: u64 = self.connection.query_row(
                "SELECT COALESCE(SUM(compressed_bytes),0) FROM (SELECT digest,MAX(compressed_bytes) AS compressed_bytes FROM checkpoint_manifests GROUP BY digest)",
                [], |r| r.get(0),
            )?;
            let add = if dest.exists() { 0 } else { total_compressed_bytes };
            if used.saturating_add(add) > self.config.full_state_quota_bytes {
                return Ok(ArchiveCheckpointDisposition::DowngradedToGeneticOnly {
                    reason: "full-state quota reached".to_string(),
                });
            }
        }
        if dest.exists() {
            self.read_checkpoint(&reference)?;
        } else {
            let staged = self.config.root.join("staging").join(format!(
                "checkpoint-{digest}-{}-{}",
                std::process::id(),
                TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&staged)?;
            for (i, (p, c)) in reference.pages.iter().zip(&compressed_pages).enumerate() {
                alife_storage::write(staged.join(format!("{i:08}-{}.zst", p.digest)), c)?;
            }
            let cleanup = || -> Result<(), ArchiveError> {
                let root = canonical_archive_root(&self.config.root)?;
                let name = staged.file_name().ok_or_else(|| integrity("checkpoint staging path has no file name"))?;
                remove_tree_without_following(&root, &root.join("staging").join(name))
            };
            match alife_storage::rename(&staged, &dest) {
                Ok(()) => {}
                Err(_) if dest.exists() => {
                    cleanup()?;
                    self.read_checkpoint(&reference)?;
                }
                Err(e) => {
                    let _ = cleanup();
                    return Err(e.into());
                }
            }
        }
        Ok(ArchiveCheckpointDisposition::Stored(reference))
    }

    fn index_manifest(&mut self, digest: Blake3Digest, manifest: &CreatureArchiveManifest) -> Result<(), ArchiveError> {
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        index_manifest_transaction(&tx, digest, manifest)?;
        tx.commit()?;
        Ok(())
    }
}

fn row_sort_key(r: &PreparedIndexedManifestRow) -> (&str, u64, u64, bool, Option<u64>) {
    (&r.source_run_id, r.organism_id.raw(), r.genome_id.raw(), r.is_life, r.death_tick.map(Tick::raw))
}

fn sorted_indexed_observations(
    by_digest: &HashMap<Blake3Digest, Vec<PreparedManifestObservation>>,
) -> Vec<PreparedManifestObservation> {
    let mut obs: Vec<_> = by_digest.values().flatten().cloned().collect();
    obs.sort_by(|l, r| {
        (
            l.digest,
            l.manifest.genetic.source_run_id.as_str(),
            l.manifest.genetic.organism_id.raw(),
            l.manifest.genetic.genome_id.raw(),
            l.indexed_rows.first().map(row_sort_key),
        )
            .cmp(&(
                r.digest,
                r.manifest.genetic.source_run_id.as_str(),
                r.manifest.genetic.organism_id.raw(),
                r.manifest.genetic.genome_id.raw(),
                r.indexed_rows.first().map(row_sort_key),
            ))
    });
    obs
}

fn collect_target_observations(
    target_keys: &[(String, OrganismId)],
    indexed_by_digest: &HashMap<Blake3Digest, Vec<PreparedManifestObservation>>,
    existing_files: Vec<ExistingManifestFile>,
) -> Vec<PreparedTargetObservation> {
    let target_idx: HashMap<(&str, OrganismId), usize> =
        target_keys.iter().enumerate().map(|(i, (run, org))| ((run.as_str(), *org), i)).collect();
    let mut targets: Vec<_> = target_keys
        .iter()
        .map(|(run, org)| PreparedTargetObservation {
            source_run_id: run.clone(),
            organism_id: *org,
            indexed_manifests: Vec::new(),
            final_manifest_files: Vec::new(),
        })
        .collect();
    for obs in sorted_indexed_observations(indexed_by_digest) {
        if let Some(&i) =
            target_idx.get(&(obs.manifest.genetic.source_run_id.as_str(), obs.manifest.genetic.organism_id))
        {
            targets[i].indexed_manifests.push(obs);
        }
    }
    for ex in existing_files {
        let Some(&i) = target_idx.get(&(ex.manifest.genetic.source_run_id.as_str(), ex.manifest.genetic.organism_id))
        else {
            continue;
        };
        let mut rows: Vec<_> = indexed_by_digest
            .get(&ex.digest)
            .into_iter()
            .flatten()
            .flat_map(|o| o.indexed_rows.iter().cloned())
            .collect();
        rows.sort_by(|l, r| row_sort_key(l).cmp(&row_sort_key(r)));
        targets[i].final_manifest_files.push(PreparedManifestObservation {
            digest: ex.digest,
            manifest: ex.manifest,
            raw_bytes: ex.raw_bytes,
            indexed: !rows.is_empty(),
            indexed_rows: rows,
        });
    }
    targets
}

fn prepared_payload_path(root: &Path, dest: PreparedPayloadDestination, digest: Blake3Digest) -> PathBuf {
    match dest {
        PreparedPayloadDestination::Asset(_) => root.join("assets").join(digest.to_string()).join("payload.bin"),
        PreparedPayloadDestination::Manifest => root.join("manifests").join(format!("{digest}.json")),
    }
}

fn validate_prepared_batch_contents(
    prepared: &PreparedCompositeBirthBatch,
    archive_root: &Path,
) -> Result<(), ArchiveError> {
    if prepared.items.is_empty()
        || prepared.items.len() > MAX_COMPOSITE_BIRTH_BATCH_ITEMS
        || prepared.observations.archive_root != archive_root
    {
        return Err(integrity("prepared composite birth batch does not belong to this archive root"));
    }
    let (mut agg, mut owned, mut dests) = (0_u64, HashSet::new(), HashSet::<PathBuf>::new());
    for p in &prepared.payloads {
        if p.bytes.is_empty() || digest_bytes(&p.bytes) != p.digest {
            return Err(integrity("prepared composite birth payload digest mismatch"));
        }
        if owned.insert(p.digest) {
            agg = ensure_prepared_byte_capacity(agg, p.bytes.len())?;
        }
        if p.destinations.is_empty() {
            return Err(integrity("prepared composite birth payload has no destination"));
        }
        for &dest in &p.destinations {
            let path = prepared_payload_path(archive_root, dest, p.digest);
            if !dests.insert(path.clone()) {
                return Err(integrity("prepared composite birth payload has a duplicate destination"));
            }
            let checked = checked_archive_path(archive_root, &path)?;
            let obs = prepared
                .observations
                .final_files
                .iter()
                .find(|o| o.destination == dest && o.expected_digest == p.digest)
                .ok_or_else(|| integrity("prepared payload is missing its final-file observation"))?;
            if obs.canonical_path != checked.canonical_path {
                return Err(integrity("prepared final-file path changed or escaped the archive root"));
            }
            if obs.existed {
                if obs.observed_digest != Some(p.digest)
                    || obs.observed_bytes != p.bytes
                    || digest_bytes(&obs.observed_bytes) != p.digest
                    || obs.size_bytes != checked_byte_len(p.bytes.len())?
                {
                    return Err(integrity("prepared final-file observation has invalid owned bytes"));
                }
            } else if obs.observed_digest.is_some() || !obs.observed_bytes.is_empty() || obs.size_bytes != 0 {
                return Err(integrity("prepared absent final-file observation has bytes"));
            }
        }
    }
    if agg != prepared.aggregate_bytes || prepared.observations.final_files.len() != dests.len() {
        return Err(integrity("prepared composite birth aggregate or destination observations changed"));
    }
    for item in &prepared.items {
        item.manifest.validate_contract()?;
        let g = &item.manifest.genetic;
        let lin =
            g.lineage_id.ok_or_else(|| integrity("prepared composite birth manifest is missing lineage identity"))?;
        if item.source_run_id != g.source_run_id
            || item.organism_id != g.organism_id
            || item.genome_id != g.genome_id
            || item.lineage_id != lin
            || item.birth_tick != g.birth_tick
            || item.manifest.life.is_some()
        {
            return Err(integrity("prepared composite birth item metadata does not match its manifest"));
        }
        let mbytes = serde_json::to_vec(&item.manifest)?;
        if digest_bytes(&mbytes) != item.manifest_digest
            || !prepared.payloads.iter().any(|p| {
                p.digest == item.manifest_digest
                    && p.bytes == mbytes
                    && p.destinations.contains(&PreparedPayloadDestination::Manifest)
            })
        {
            return Err(integrity("prepared composite birth manifest bytes or digest changed"));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct StagedCompositePublication {
    destination: PreparedPayloadDestination,
    digest: Blake3Digest,
    bytes: Vec<u8>,
    final_path: PathBuf,
    staged_path: PathBuf,
}
#[derive(Debug)]
struct BatchStagingAllocationFailure {
    operation: ArchiveError,
    owned_path: Option<PathBuf>,
}
impl From<ArchiveError> for BatchStagingAllocationFailure {
    fn from(operation: ArchiveError) -> Self {
        Self { operation, owned_path: None }
    }
}
impl From<std::io::Error> for BatchStagingAllocationFailure {
    fn from(op: std::io::Error) -> Self {
        ArchiveError::Io(op).into()
    }
}
#[derive(Debug)]
struct NewCompositeFinalFile {
    path: PathBuf,
    digest: Blake3Digest,
    bytes: Vec<u8>,
}

fn require_real_dir(archive_root: &Path, path: &Path, msg: &str) -> Result<PathBuf, ArchiveError> {
    let checked = checked_archive_path(archive_root, path)?;
    if !checked.existed || checked.canonical_path != path {
        return Err(integrity(msg));
    }
    let meta = fs::symlink_metadata(&checked.canonical_path)?;
    if archive_metadata_is_reparse_point(&meta) || !meta.is_dir() {
        return Err(integrity(msg));
    }
    Ok(checked.canonical_path)
}

fn create_batch_staging_directory(archive_root: &Path) -> Result<PathBuf, BatchStagingAllocationFailure> {
    let staging_root = archive_root.join("staging");
    let canonical_staging =
        require_real_dir(archive_root, &staging_root, "archive staging root must be a real directory")?;
    for _ in 0..128 {
        let batch = canonical_staging.join(format!(
            "batch-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        require_real_dir(archive_root, &staging_root, "archive staging root changed during batch allocation")?;
        match fs::create_dir(&batch) {
            Ok(()) => {
                if let Err(op) =
                    require_real_dir(archive_root, &batch, "allocated composite staging path is not a real directory")
                {
                    return Err(BatchStagingAllocationFailure {
                        operation: integrity(format!(
                            "allocated composite staging path validation failed at {}: {op}",
                            batch.display()
                        )),
                        owned_path: Some(batch),
                    });
                }
                return Ok(batch);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(integrity("could not allocate a unique composite birth staging directory").into())
}

fn wait_for_composite_birth_lease_release(archive_root: &Path, lease_file_name: &str) -> Result<(), ArchiveError> {
    let lease_path = archive_root.join("staging").join(lease_file_name);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let checked = checked_archive_path(archive_root, &lease_path)?;
        if !checked.existed {
            return Ok(());
        }
        let meta = fs::symlink_metadata(&checked.canonical_path)?;
        if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
            return Err(integrity(format!("composite birth lease is not a regular file at {}", lease_path.display())));
        }
        if Instant::now() >= deadline {
            return Err(integrity(format!("composite birth lease was not released at {}", lease_path.display())));
        }
        std::thread::yield_now();
    }
}

fn prepare_composite_birth_publication_lease(archive_root: &Path) -> Result<(), ArchiveError> {
    let lease_path = archive_root.join("staging").join(COMPOSITE_BIRTH_PUBLICATION_LEASE_FILE);
    let checked = checked_archive_path(archive_root, &lease_path)?;
    if !checked.existed {
        return Ok(());
    }
    let meta = fs::symlink_metadata(&checked.canonical_path)?;
    if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
        return Err(integrity(format!(
            "composite birth publication lease is not a regular file at {}",
            lease_path.display()
        )));
    }
    let mut lease = OpenOptions::new().write(true).truncate(true).open(&checked.canonical_path)?;
    alife_storage::write_all(&checked.canonical_path, &mut lease, b"ready")?;
    lease.sync_all()?;
    wait_for_composite_birth_lease_release(archive_root, COMPOSITE_BIRTH_PUBLICATION_LEASE_FILE)
}

fn stage_composite_payloads(
    archive_root: &Path,
    batch_staging: &Path,
    payloads: &[PreparedArchivePayload],
    publications: &mut Vec<StagedCompositePublication>,
) -> Result<(), ArchiveError> {
    wait_for_composite_birth_lease_release(archive_root, COMPOSITE_BIRTH_STAGE_LEASE_FILE)?;
    let mut idx = 0_u64;
    for p in payloads {
        for &dest in &p.destinations {
            let staged_path = batch_staging.join(format!("payload-{idx:08}-{}", p.digest));
            idx = idx.checked_add(1).ok_or_else(|| integrity("composite staging file index overflow"))?;
            let mut file = OpenOptions::new().create_new(true).write(true).open(&staged_path)?;
            publications.push(StagedCompositePublication {
                destination: dest,
                digest: p.digest,
                bytes: p.bytes.clone(),
                final_path: prepared_payload_path(archive_root, dest, p.digest),
                staged_path: staged_path.clone(),
            });
            alife_storage::write_all(&staged_path, &mut file, &p.bytes)?;
            file.sync_all()?;
            drop(file);
            let written = fs::read(&staged_path)?;
            if written != p.bytes || digest_bytes(&written) != p.digest {
                return Err(integrity(format!(
                    "staged composite payload digest mismatch at {}",
                    staged_path.display()
                )));
            }
        }
    }
    prepare_composite_birth_publication_lease(archive_root)
}

fn rename_staged_publication(staged: &Path, final_path: &Path) -> Result<(), std::io::Error> {
    #[cfg(windows)]
    {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match alife_storage::rename(staged, final_path) {
                Ok(()) => return Ok(()),
                Err(e) if e.raw_os_error() == Some(32) && Instant::now() < deadline => std::thread::yield_now(),
                Err(e) => return Err(e),
            }
        }
    }
    #[cfg(not(windows))]
    alife_storage::rename(staged, final_path)
}

fn verify_existing_equal(path: &Path, bytes: &[u8], digest: Blake3Digest) -> Result<(), ArchiveError> {
    let existing = read_regular_archive_file(path)?;
    if existing != bytes || digest_bytes(&existing) != digest {
        return Err(integrity(format!("content-addressed collision at {}", path.display())));
    }
    Ok(())
}

fn publish_composite_payloads(
    archive_root: &Path,
    publications: &[StagedCompositePublication],
    new_final_files: &mut Vec<NewCompositeFinalFile>,
    created_directories: &mut Vec<PathBuf>,
) -> Result<(), ArchiveError> {
    for pub_item in publications {
        let checked = checked_archive_path(archive_root, &pub_item.final_path)?;
        if checked.existed {
            verify_existing_equal(&checked.canonical_path, &pub_item.bytes, pub_item.digest)?;
            continue;
        }
        ensure_final_parent_directory(archive_root, pub_item.destination, &pub_item.final_path, created_directories)?;
        let checked = checked_archive_path(archive_root, &pub_item.final_path)?;
        if checked.existed {
            verify_existing_equal(&checked.canonical_path, &pub_item.bytes, pub_item.digest)?;
            continue;
        }
        match rename_staged_publication(&pub_item.staged_path, &pub_item.final_path) {
            Ok(()) => new_final_files.push(NewCompositeFinalFile {
                path: pub_item.final_path.clone(),
                digest: pub_item.digest,
                bytes: pub_item.bytes.clone(),
            }),
            Err(error) => match read_regular_archive_file(&pub_item.final_path) {
                Ok(ex) if ex == pub_item.bytes && digest_bytes(&ex) == pub_item.digest => continue,
                Ok(_) => {
                    return Err(integrity(format!("content-addressed collision at {}", pub_item.final_path.display())))
                }
                Err(re) => {
                    return Err(integrity(format!(
                        "could not publish {}: {error}; {re}",
                        pub_item.final_path.display()
                    )))
                }
            },
        }
        let final_bytes = read_regular_archive_file(&pub_item.final_path)?;
        if final_bytes != pub_item.bytes || digest_bytes(&final_bytes) != pub_item.digest {
            return Err(integrity(format!("published composite payload changed at {}", pub_item.final_path.display())));
        }
    }
    Ok(())
}

fn ensure_final_parent_directory(
    archive_root: &Path,
    dest: PreparedPayloadDestination,
    final_path: &Path,
    created_directories: &mut Vec<PathBuf>,
) -> Result<(), ArchiveError> {
    let shared_root = match dest {
        PreparedPayloadDestination::Asset(_) => archive_root.join("assets"),
        PreparedPayloadDestination::Manifest => archive_root.join("manifests"),
    };
    require_real_dir(archive_root, &shared_root, "archive shared payload root must be a real directory")?;
    let parent = final_path.parent().ok_or_else(|| integrity("archive payload has no parent"))?;
    if parent == shared_root {
        return Ok(());
    }
    if !parent.starts_with(&shared_root) {
        return Err(integrity("archive payload parent escapes its shared root"));
    }
    let checked = checked_archive_path(archive_root, parent)?;
    if checked.existed {
        let meta = fs::symlink_metadata(&checked.canonical_path)?;
        if archive_metadata_is_reparse_point(&meta) || !meta.is_dir() {
            return Err(integrity(format!("archive payload parent is not a real directory at {}", parent.display())));
        }
        if checked.canonical_path != parent {
            return Err(integrity("archive payload parent changed its canonical location"));
        }
    } else {
        fs::create_dir(&checked.canonical_path)?;
        created_directories.push(checked.canonical_path);
        require_real_dir(
            archive_root,
            parent,
            &format!("created archive payload parent is not a real directory at {}", parent.display()),
        )?;
    }
    Ok(())
}

fn read_regular_archive_file(path: &Path) -> Result<Vec<u8>, ArchiveError> {
    let meta = fs::symlink_metadata(path)?;
    if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
        return Err(integrity(format!("archive final destination is not a regular file at {}", path.display())));
    }
    Ok(fs::read(path)?)
}

fn revalidate_archive_deletion_target(archive_root: &Path, candidate: &Path) -> Result<Option<PathBuf>, ArchiveError> {
    let rel = candidate
        .strip_prefix(archive_root)
        .map_err(|_| integrity("archive path escapes the canonical archive root"))?;
    if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(integrity("archive path contains unsafe components"));
    }
    if canonical_archive_root(archive_root)? != archive_root {
        return Err(integrity("archive root changed before cleanup deletion"));
    }
    let checked = checked_archive_path(archive_root, candidate)?;
    if !checked.existed {
        return Ok(None);
    }
    if checked.canonical_path != candidate {
        return Err(integrity(format!("cleanup target changed canonical location at {}", candidate.display())));
    }
    if archive_metadata_is_reparse_point(&fs::symlink_metadata(&checked.canonical_path)?) {
        return Err(integrity(format!(
            "cleanup target is a symbolic link or reparse point at {}",
            candidate.display()
        )));
    }
    Ok(Some(checked.canonical_path))
}

fn remove_tree_without_following(archive_root: &Path, target: &Path) -> Result<(), ArchiveError> {
    let Some(path) = revalidate_archive_deletion_target(archive_root, target)? else { return Ok(()) };
    if fs::symlink_metadata(&path)?.is_dir() {
        for entry in fs::read_dir(&path)? {
            remove_tree_without_following(archive_root, &entry?.path())?;
        }
        let Some(del) = revalidate_archive_deletion_target(archive_root, &path)? else { return Ok(()) };
        if fs::read_dir(&del)?.next().is_some() {
            return Err(integrity(format!("preserved non-empty cleanup directory {}", del.display())));
        }
        fs::remove_dir(del)?;
    } else if let Some(del) = revalidate_archive_deletion_target(archive_root, &path)? {
        alife_storage::remove_file(del)?;
    }
    Ok(())
}

fn clear_archive_staging_for_open(archive_root: &Path) -> Result<(), ArchiveError> {
    let staging = archive_root.join("staging");
    let checked = checked_archive_path(archive_root, &staging)?;
    if !checked.existed {
        return Ok(());
    }
    let meta = fs::symlink_metadata(&checked.canonical_path)?;
    if archive_metadata_is_reparse_point(&meta) || !meta.is_dir() {
        return Err(integrity("archive staging root must be a real directory"));
    }
    for entry in fs::read_dir(&checked.canonical_path)? {
        remove_tree_without_following(archive_root, &entry?.path())?;
    }
    Ok(())
}

fn remove_verified_owned_file(
    archive_root: &Path,
    candidate: &Path,
    expected_bytes: &[u8],
    expected_digest: Blake3Digest,
    required_parent: Option<&Path>,
    skip_if: impl FnOnce() -> bool,
    label: &str,
) -> Result<(), String> {
    let Some(path) = revalidate_archive_deletion_target(archive_root, candidate)
        .map_err(|e| format!("could not prove {label} ownership at {}: {e}", candidate.display()))?
    else {
        return Ok(());
    };
    if required_parent.is_some_and(|p| path.parent() != Some(p)) {
        return Err(format!("staged publication escaped its batch directory at {}", candidate.display()));
    }
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("could not inspect {label} {}: {e}", path.display())),
    };
    if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
        return Err(format!("preserved changed {label} {}", path.display()));
    }
    let current = fs::read(&path).map_err(|e| format!("could not read {label} {}: {e}", path.display()))?;
    if current != expected_bytes || digest_bytes(&current) != expected_digest {
        return Err(format!("preserved changed {label} {}", path.display()));
    }
    if skip_if() {
        return Ok(());
    }
    let Some(del) = revalidate_archive_deletion_target(archive_root, &path)
        .map_err(|e| format!("could not prove {label} ownership at {}: {e}", path.display()))?
    else {
        return Ok(());
    };
    if let Err(e) = alife_storage::remove_file(&del) {
        if e.kind() != std::io::ErrorKind::NotFound {
            return Err(format!("could not remove {label} {}: {e}", del.display()));
        }
    }
    Ok(())
}

fn cleanup_failed_composite_batch(
    library: &LineageLibrary,
    archive_root: &Path,
    batch_staging: Option<&Path>,
    staged_publications: &[StagedCompositePublication],
    new_final_files: &[NewCompositeFinalFile],
    created_directories: &[PathBuf],
) -> Result<(), ArchiveError> {
    let mut failures = Vec::new();
    let referenced = match library.indexed_archive_digests() {
        Ok(d) => Some(d),
        Err(e) => {
            failures.push(format!("could not inspect committed archive references: {e}"));
            None
        }
    };
    for f in new_final_files.iter().rev() {
        let res = remove_verified_owned_file(
            archive_root,
            &f.path,
            &f.bytes,
            f.digest,
            None,
            || referenced.as_ref().is_none_or(|r| r.contains(&f.digest)),
            "final path",
        );
        if let Err(e) = res {
            failures.push(e);
        }
    }
    for dir in created_directories.iter().rev() {
        let res = (|| -> Result<(), String> {
            let Some(path) = revalidate_archive_deletion_target(archive_root, dir)
                .map_err(|e| format!("could not prove created directory ownership at {}: {e}", dir.display()))?
            else {
                return Ok(());
            };
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(format!("could not inspect directory {}: {e}", path.display())),
            };
            if archive_metadata_is_reparse_point(&meta) || !meta.is_dir() {
                return Err(format!("preserved changed directory {}", path.display()));
            }
            match fs::read_dir(&path)
                .map_err(|e| format!("could not inspect created directory {}: {e}", path.display()))?
                .next()
            {
                Some(Ok(_)) => return Err(format!("preserved non-empty created directory {}", path.display())),
                Some(Err(e)) => return Err(format!("could not inspect created directory {}: {e}", path.display())),
                None => {}
            }
            let Some(del) = revalidate_archive_deletion_target(archive_root, &path)
                .map_err(|e| format!("could not prove created directory ownership at {}: {e}", path.display()))?
            else {
                return Ok(());
            };
            match fs::remove_dir(&del) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::DirectoryNotEmpty => {
                    Err(format!("preserved non-empty created directory {}", del.display()))
                }
                Err(e) => Err(format!("could not remove directory {}: {e}", del.display())),
            }
        })();
        if let Err(e) = res {
            failures.push(e);
        }
    }
    if let Some(batch) = batch_staging {
        if let Err(e) = cleanup_batch_staging_directory(archive_root, batch, staged_publications) {
            failures.push(format!("batch staging cleanup at {}: {e}", batch.display()));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(integrity(failures.join("; ")))
    }
}

fn cleanup_batch_staging_directory(
    archive_root: &Path,
    batch_staging: &Path,
    staged_publications: &[StagedCompositePublication],
) -> Result<(), ArchiveError> {
    let staging_root = archive_root.join("staging");
    let batch_name = batch_staging
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| integrity("composite batch staging path has no direct-child name"))?;
    if batch_staging.parent() != Some(staging_root.as_path()) || !batch_name.starts_with("batch-") {
        return Err(integrity("composite batch staging path is not this operation's direct child"));
    }
    if canonical_archive_root(archive_root)? != archive_root {
        return Err(integrity("archive root changed before staging cleanup"));
    }
    require_real_dir(archive_root, &staging_root, "archive staging root changed before staging cleanup")?;
    let checked_batch = checked_archive_path(archive_root, batch_staging)?;
    if !checked_batch.existed {
        return Ok(());
    }
    require_real_dir(archive_root, batch_staging, "composite batch staging path is not a real directory")?;

    let mut expected_paths = HashSet::with_capacity(staged_publications.len());
    let mut failures = Vec::new();
    for p in staged_publications {
        expected_paths.insert(p.staged_path.clone());
        if p.staged_path.parent() != Some(batch_staging) {
            failures.push(format!("staged publication is not a direct child of {}", batch_staging.display()));
            continue;
        }
        if let Err(e) = remove_verified_owned_file(
            archive_root,
            &p.staged_path,
            &p.bytes,
            p.digest,
            Some(batch_staging),
            || false,
            "staging path",
        ) {
            failures.push(e);
        }
    }
    let checked_batch = checked_archive_path(archive_root, batch_staging)?;
    if checked_batch.existed {
        let mut has_remaining = false;
        for entry in fs::read_dir(&checked_batch.canonical_path)? {
            let path = entry?.path();
            has_remaining = true;
            if !expected_paths.contains(&path) {
                failures.push(format!("preserved residual staging path {}", path.display()));
            }
        }
        if !has_remaining {
            if let Some(del) = revalidate_archive_deletion_target(archive_root, batch_staging)? {
                match fs::remove_dir(&del) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) if e.kind() == std::io::ErrorKind::DirectoryNotEmpty => {
                        failures.push(format!("preserved non-empty staging directory {}", del.display()));
                    }
                    Err(e) => failures.push(format!("could not remove staging directory {}: {e}", del.display())),
                }
            }
        } else {
            failures.push(format!("preserved non-empty staging directory {}", checked_batch.canonical_path.display()));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(integrity(failures.join("; ")))
    }
}

fn combine_composite_batch_failure(
    op: ArchiveError,
    rollback: Option<rusqlite::Error>,
    cleanup: Option<ArchiveError>,
) -> ArchiveError {
    if rollback.is_none() && cleanup.is_none() {
        return op;
    }
    let mut details = Vec::new();
    if let Some(e) = rollback {
        details.push(format!("database rollback failed: {e}"));
    }
    if let Some(e) = cleanup {
        details.push(format!("batch cleanup failed: {e}"));
    }
    integrity(format!("{op}; {}", details.join("; ")))
}

fn index_composite_manifest_transaction(
    tx: &Transaction<'_>,
    digest: Blake3Digest,
    manifest: &CreatureArchiveManifest,
) -> Result<(), ArchiveError> {
    manifest.validate_contract()?;
    if manifest.life.is_some() || digest_bytes(&serde_json::to_vec(manifest)?) != digest {
        return Err(integrity("composite batch can index only an exact birth manifest"));
    }
    let hex = digest.to_string();
    let org_str = manifest.genetic.organism_id.raw().to_string();
    let gen_str = manifest.genetic.genome_id.raw().to_string();
    let key = params![hex, manifest.genetic.source_run_id, org_str, gen_str];
    let inserted = tx.execute(
        "INSERT INTO manifests(digest,source_run_id,organism_id,genome_id,is_life,death_tick)
         VALUES(?1,?2,?3,?4,0,NULL) ON CONFLICT(digest) DO NOTHING",
        key,
    )?;
    if inserted == 0
        && !tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM manifests WHERE digest=?1 AND source_run_id=?2
         AND organism_id=?3 AND genome_id=?4 AND is_life=0 AND death_tick IS NULL)",
            key,
            |row| row.get::<_, bool>(0),
        )?
    {
        return Err(integrity("existing manifest digest row is incompatible with the prepared birth"));
    }
    Ok(())
}

fn validate_foundation_identity(
    input: &CompositeGeneticArchiveBatchInput<'_>,
    phenotype: &BrainPhenotype,
) -> Result<(), ArchiveError> {
    let abi = phenotype.foundation_abi();
    if abi.capacity_class_id() != input.foundation.brain_class_id
        || abi.foundation_id().map(|id| id.raw()) != Some(input.foundation.foundation_id)
        || abi.foundation_version().map(|v| v.raw()) != Some(u32::from(input.foundation.version))
        || abi.compatibility_family_id().map(|f| f.raw()) != Some(input.foundation.compatibility_family_id)
        || abi.foundation_payload_digest() != Some(input.foundation_content_digest)
    {
        return Err(integrity("composite birth foundation identity does not match phenotype ABI"));
    }
    Ok(())
}

fn validate_genetic_foundation_asset(
    phenotype: &BrainPhenotype,
    foundation_bytes: Option<&[u8]>,
) -> Result<(), ArchiveError> {
    let abi = phenotype.foundation_abi();
    match (foundation_bytes, abi.foundation_payload_digest()) {
        (None, None) => Ok(()),
        (Some(bytes), Some(expected_digest)) => {
            let foundation = FoundationWeightAsset::decode_canonical(bytes)?;
            if foundation.encode_canonical()? != bytes {
                return Err(integrity("genetic birth foundation bytes are not canonical"));
            }
            foundation.validate_against(phenotype)?;
            let fm = foundation.manifest();
            if abi.foundation_id() != Some(fm.foundation_id())
                || abi.foundation_version() != Some(fm.foundation_version())
                || abi.compatibility_family_id() != Some(fm.compatibility_family_id())
                || foundation.digest() != expected_digest
            {
                return Err(integrity("genetic birth foundation provenance does not match phenotype ABI"));
            }
            Ok(())
        }
        _ => Err(integrity("genetic birth foundation bytes do not match phenotype ABI")),
    }
}

fn checked_byte_len(len: usize) -> Result<u64, ArchiveError> {
    u64::try_from(len).map_err(|_| integrity("archive byte count does not fit u64"))
}

fn lineage_genome_schema_version(bytes: &[u8]) -> Result<u16, ArchiveError> {
    serde_json::from_slice::<serde_json::Value>(bytes)?
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v != 0)
        .ok_or_else(|| integrity("lineage genome display record has no supported schema version"))
}

fn ensure_prepared_byte_capacity(current: u64, len: usize) -> Result<u64, ArchiveError> {
    let next = current
        .checked_add(checked_byte_len(len)?)
        .ok_or_else(|| integrity("prepared composite birth aggregate byte overflow"))?;
    if next > MAX_COMPOSITE_BIRTH_BATCH_BYTES {
        return Err(integrity(format!(
            "prepared composite birth aggregate exceeds {MAX_COMPOSITE_BIRTH_BATCH_BYTES} bytes"
        )));
    }
    Ok(next)
}

#[cfg(windows)]
pub(crate) fn archive_metadata_is_reparse_point(m: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    m.file_type().is_symlink() || m.file_attributes() & 0x400 != 0
}
#[cfg(not(windows))]
pub(crate) fn archive_metadata_is_reparse_point(m: &fs::Metadata) -> bool {
    m.file_type().is_symlink()
}

fn canonical_real_dir(root: &Path, label: &str) -> Result<PathBuf, ArchiveError> {
    let m = fs::symlink_metadata(root)?;
    if archive_metadata_is_reparse_point(&m) || !m.is_dir() {
        return Err(integrity(format!("{label} must be a real directory")));
    }
    let canonical = root.canonicalize()?;
    let cm = fs::symlink_metadata(&canonical)?;
    if archive_metadata_is_reparse_point(&cm) || !cm.is_dir() {
        return Err(integrity(format!("canonical {label} must be a real directory")));
    }
    Ok(canonical)
}

fn canonical_archive_root(root: &Path) -> Result<PathBuf, ArchiveError> {
    canonical_real_dir(root, "archive root")
}

#[derive(Debug)]
struct CheckedArchivePath {
    canonical_path: PathBuf,
    existed: bool,
}

fn checked_archive_path(archive_root: &Path, candidate: &Path) -> Result<CheckedArchivePath, ArchiveError> {
    let rel = candidate
        .strip_prefix(archive_root)
        .map_err(|_| integrity("archive path escapes the canonical archive root"))?;
    let components: Vec<_> = rel.components().collect();
    if components.is_empty() {
        return Ok(CheckedArchivePath { canonical_path: archive_root.to_path_buf(), existed: true });
    }
    if components.iter().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(integrity("archive path contains unsafe components"));
    }

    let mut current = archive_root.to_path_buf();
    for (i, comp) in components.iter().enumerate() {
        current.push(comp.as_os_str());
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if archive_metadata_is_reparse_point(&meta) {
                    return Err(integrity(format!(
                        "archive path contains a symbolic link or reparse point at {}",
                        current.display()
                    )));
                }
                let canonical = current.canonicalize()?;
                if !canonical.starts_with(archive_root) {
                    return Err(integrity("canonical archive path escapes the archive root"));
                }
                if i + 1 < components.len() && !meta.is_dir() {
                    return Err(integrity("archive path parent is not a directory"));
                }
                if i + 1 == components.len() {
                    return Ok(CheckedArchivePath { canonical_path: canonical, existed: true });
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let parent_canon =
                    current.parent().ok_or_else(|| integrity("archive path has no parent"))?.canonicalize()?;
                if !parent_canon.starts_with(archive_root) {
                    return Err(integrity("canonical archive parent escapes the archive root"));
                }
                let mut out =
                    parent_canon.join(current.file_name().ok_or_else(|| integrity("archive path has no file name"))?);
                for rem in &components[i + 1..] {
                    out.push(rem.as_os_str());
                }
                return Ok(CheckedArchivePath { canonical_path: out, existed: false });
            }
            Err(e) => return Err(e.into()),
        }
    }
    Err(integrity("archive path validation did not resolve"))
}

fn register_prepared_payload(
    payloads: &mut Vec<PreparedArchivePayload>,
    bytes: Vec<u8>,
    dest: PreparedPayloadDestination,
    aggregate_bytes: &mut u64,
) -> Result<Blake3Digest, ArchiveError> {
    let digest = digest_bytes(&bytes);
    if let Some(ex) = payloads.iter_mut().find(|p| p.digest == digest) {
        if ex.bytes != bytes {
            return Err(integrity("same-digest/different-byte prepared CAS collision"));
        }
        if !ex.destinations.contains(&dest) {
            ex.destinations.push(dest);
        }
        return Ok(digest);
    }
    *aggregate_bytes = ensure_prepared_byte_capacity(*aggregate_bytes, bytes.len())?;
    payloads.push(PreparedArchivePayload { digest, bytes, destinations: vec![dest] });
    Ok(digest)
}

fn observe_prepared_final_file(
    archive_root: &Path,
    dest: PreparedPayloadDestination,
    digest: Blake3Digest,
    bytes: &[u8],
) -> Result<PreparedFinalFileObservation, ArchiveError> {
    let checked = checked_archive_path(archive_root, &prepared_payload_path(archive_root, dest, digest))?;
    if !checked.existed {
        return Ok(PreparedFinalFileObservation {
            destination: dest,
            expected_digest: digest,
            canonical_path: checked.canonical_path,
            existed: false,
            observed_bytes: Vec::new(),
            observed_digest: None,
            size_bytes: 0,
        });
    }
    let existing = read_regular_archive_file(&checked.canonical_path)?;
    let observed_digest = digest_bytes(&existing);
    if observed_digest != digest || existing != bytes {
        return Err(integrity(format!(
            "prepared final file has a content-addressed collision at {}",
            checked.canonical_path.display()
        )));
    }
    let size_bytes = checked_byte_len(existing.len())?;
    Ok(PreparedFinalFileObservation {
        destination: dest,
        expected_digest: digest,
        canonical_path: checked.canonical_path,
        existed: true,
        observed_bytes: existing,
        observed_digest: Some(observed_digest),
        size_bytes,
    })
}

struct IndexedManifestEntry {
    digest: Blake3Digest,
    source_run_id: String,
    organism_id: OrganismId,
    genome_id: GenomeId,
    is_life: bool,
    death_tick: Option<Tick>,
    checkpoint: Option<(Blake3Digest, ArchiveCheckpointRetention, u64)>,
}

enum IndexOpenAttemptError {
    Corrupt(ArchiveError),
    Fatal(ArchiveError),
}

fn is_sqlite_index_corruption(error: &ArchiveError) -> bool {
    matches!(
        error,
        ArchiveError::Sqlite(sql_err)
            if matches!(
                sql_err.sqlite_error_code(),
                Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase)
            )
    )
}

fn classify_index_error(error: ArchiveError) -> IndexOpenAttemptError {
    if is_sqlite_index_corruption(&error) {
        IndexOpenAttemptError::Corrupt(error)
    } else {
        IndexOpenAttemptError::Fatal(error)
    }
}

fn read_regular_archive_file_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, ArchiveError> {
    let meta = fs::symlink_metadata(path)?;
    if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
        return Err(integrity(format!("archive final destination is not a regular file at {}", path.display())));
    }
    if meta.len() > max_bytes {
        return Err(integrity(format!("archive file exceeds {max_bytes} byte limit at {}", path.display())));
    }
    let read_limit = max_bytes.checked_add(1).ok_or_else(|| integrity("archive byte limit overflow"))?;
    let file = OpenOptions::new().read(true).open(path)?;
    let mut bytes = Vec::new();
    file.take(read_limit).read_to_end(&mut bytes)?;
    if checked_byte_len(bytes.len())? > max_bytes {
        return Err(integrity(format!("archive file exceeds {max_bytes} byte limit at {}", path.display())));
    }
    Ok(bytes)
}

fn scan_manifests_for_index(archive_root: &Path) -> Result<Vec<IndexedManifestEntry>, ArchiveError> {
    let manifests_dir = checked_archive_path(archive_root, &archive_root.join("manifests"))?;
    let mut paths = Vec::new();
    for entry in fs::read_dir(manifests_dir.canonical_path)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            if paths.len() >= MAX_REBUILD_MANIFEST_COUNT {
                return Err(integrity(format!(
                    "archive manifest count exceeds rebuild limit of {MAX_REBUILD_MANIFEST_COUNT}"
                )));
            }
            paths.push(path);
        }
    }
    paths.sort_by_key(|p| p.file_name().map(ToOwned::to_owned));

    let mut rows = Vec::with_capacity(paths.len());
    for path in paths {
        let stem = path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| integrity("invalid manifest file name"))?;
        let checked = checked_archive_path(archive_root, &path)?;
        let bytes = read_regular_archive_file_bounded(&checked.canonical_path, MAX_MANIFEST_BYTES)?;
        let digest = digest_bytes(&bytes);
        if stem != digest.to_string() {
            return Err(integrity("manifest path does not match content digest"));
        }
        let manifest: CreatureArchiveManifest = serde_json::from_slice(&bytes)?;
        manifest.validate_contract()?;
        validate_run_id(&manifest.genetic.source_run_id)?;
        let checkpoint = match &manifest.life {
            Some(CreatureLifeArchiveRecord { checkpoint: ArchiveCheckpointDisposition::Stored(r), .. }) => {
                Some((r.digest, r.retention, r.total_compressed_bytes))
            }
            _ => None,
        };
        rows.push(IndexedManifestEntry {
            digest,
            source_run_id: manifest.genetic.source_run_id,
            organism_id: manifest.genetic.organism_id,
            genome_id: manifest.genetic.genome_id,
            is_life: manifest.life.is_some(),
            death_tick: manifest.life.as_ref().map(|l| l.death_tick),
            checkpoint,
        });
    }
    Ok(rows)
}

fn collect_removable_index_files(archive_root: &Path, file_names: &[&str]) -> Result<Vec<PathBuf>, ArchiveError> {
    let mut removable = Vec::with_capacity(file_names.len());
    for &file_name in file_names {
        let candidate = archive_root.join(file_name);
        let Some(path) = revalidate_archive_deletion_target(archive_root, &candidate)? else {
            continue;
        };
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
            return Err(integrity(format!("archive index path is not a regular file at {}", path.display())));
        }
        if meta.permissions().readonly() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!("refusing to remove read-only archive index file {}", path.display()),
            )
            .into());
        }
        removable.push(path);
    }
    Ok(removable)
}

fn remove_index_sidecars_if_db_absent(archive_root: &Path) -> Result<bool, ArchiveError> {
    let removable = collect_removable_index_files(archive_root, &INDEX_SIDECAR_NAMES)?;
    if checked_archive_path(archive_root, &archive_root.join(INDEX_FILE_NAME))?.existed {
        return Ok(true);
    }
    for path in removable {
        if checked_archive_path(archive_root, &archive_root.join(INDEX_FILE_NAME))?.existed {
            return Ok(true);
        }
        let Some(del) = revalidate_archive_deletion_target(archive_root, &path)? else {
            continue;
        };
        match alife_storage::remove_file(del) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(false)
}

fn remove_corrupt_index_files(archive_root: &Path) -> Result<(), ArchiveError> {
    let removable = collect_removable_index_files(archive_root, &INDEX_ALL_FILE_NAMES)?;
    for path in removable {
        let Some(del) = revalidate_archive_deletion_target(archive_root, &path)? else {
            continue;
        };
        match alife_storage::remove_file(del) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn index_quick_check_ok(conn: &Connection) -> Result<bool, ArchiveError> {
    let mut stmt = conn.prepare("PRAGMA quick_check(1)")?;
    let mut rows = stmt.query([])?;
    let status = rows.next()?.map(|row| row.get::<_, String>(0)).transpose()?;
    let Some(status) = status else {
        return Ok(false);
    };
    Ok(status.eq_ignore_ascii_case("ok") && rows.next()?.is_none())
}

fn index_table_schema_matches(
    conn: &Connection,
    table_name: &str,
    pragma_sql: &str,
    expected_columns: &[(&str, i64)],
) -> Result<bool, ArchiveError> {
    let mut type_stmt = conn.prepare("SELECT type FROM sqlite_master WHERE lower(name)=?1")?;
    let mut type_rows = type_stmt.query([table_name])?;
    let object_type = type_rows.next()?.map(|row| row.get::<_, String>(0)).transpose()?;
    if object_type.as_deref() != Some("table") || type_rows.next()?.is_some() {
        return Ok(false);
    }
    let mut info_stmt = conn.prepare(pragma_sql)?;
    let cols = info_stmt
        .query_map([], |row| Ok((row.get::<_, String>(1)?, row.get::<_, i64>(5)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(cols.len() == expected_columns.len()
        && cols.iter().zip(expected_columns).all(|((col, pk), &(exp_col, exp_pk))| col == exp_col && *pk == exp_pk))
}

fn verify_index_integrity_and_schema(conn: &Connection) -> Result<bool, ArchiveError> {
    if !index_quick_check_ok(conn)? {
        return Ok(false);
    }
    if !index_table_schema_matches(
        conn,
        "manifests",
        "PRAGMA table_info(manifests)",
        &[("digest", 1), ("source_run_id", 0), ("organism_id", 0), ("genome_id", 0), ("is_life", 0), ("death_tick", 0)],
    )? {
        return Ok(false);
    }
    if !index_table_schema_matches(
        conn,
        "checkpoint_manifests",
        "PRAGMA table_info(checkpoint_manifests)",
        &[("digest", 1), ("source_run_id", 0), ("retention", 0), ("compressed_bytes", 0), ("manifest_digest", 2)],
    )? {
        return Ok(false);
    }
    let mut idx_stmt = conn.prepare("SELECT type, tbl_name FROM sqlite_master WHERE lower(name)=?1")?;
    let mut idx_rows = idx_stmt.query(["checkpoint_manifests_by_run_retention"])?;
    if let Some(row) = idx_rows.next()? {
        let object_type: String = row.get(0)?;
        let tbl_name: String = row.get(1)?;
        if object_type != "index"
            || !tbl_name.eq_ignore_ascii_case("checkpoint_manifests")
            || idx_rows.next()?.is_some()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn populate_index_transaction(tx: &Transaction<'_>, entries: &[IndexedManifestEntry]) -> Result<(), ArchiveError> {
    tx.execute("DELETE FROM checkpoint_manifests", [])?;
    tx.execute("DELETE FROM manifests", [])?;
    let mut insert_manifest = tx.prepare(
        "INSERT OR REPLACE INTO manifests(digest,source_run_id,organism_id,genome_id,is_life,death_tick) VALUES(?1,?2,?3,?4,?5,?6)",
    )?;
    let mut insert_checkpoint = tx.prepare(
        "INSERT OR REPLACE INTO checkpoint_manifests(digest,source_run_id,retention,compressed_bytes,manifest_digest) VALUES(?1,?2,?3,?4,?5)",
    )?;
    for entry in entries {
        let hex = entry.digest.to_string();
        insert_manifest.execute(params![
            hex,
            entry.source_run_id,
            entry.organism_id.raw().to_string(),
            entry.genome_id.raw().to_string(),
            i64::from(entry.is_life),
            entry.death_tick.map(|t| t.raw().to_string()),
        ])?;
        if let Some((cp_digest, retention, compressed_bytes)) = entry.checkpoint {
            insert_checkpoint.execute(params![
                cp_digest.to_string(),
                entry.source_run_id,
                retention_slug(retention),
                compressed_bytes,
                hex,
            ])?;
        }
    }
    Ok(())
}

fn apply_index_rebuild(conn: &mut Connection, archive_root: &Path, clear_staging: bool) -> Result<(), ArchiveError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let entries = scan_manifests_for_index(archive_root)?;
    populate_index_transaction(&tx, &entries)?;
    if clear_staging {
        clear_archive_staging_for_open(archive_root)?;
        fs::create_dir_all(archive_root.join("staging"))?;
    }
    tx.commit()?;
    Ok(())
}

fn try_open_and_populate_index(
    db_path: &Path,
    archive_root: &Path,
    verify_existing: bool,
) -> Result<Connection, IndexOpenAttemptError> {
    let mut conn = open_index_connection(db_path, false).map_err(classify_index_error)?;
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| classify_index_error(ArchiveError::from(e)))?;
    if verify_existing {
        match verify_index_integrity_and_schema(&tx) {
            Ok(true) => {}
            Ok(false) => {
                return Err(IndexOpenAttemptError::Corrupt(integrity(
                    "archive SQLite index failed integrity or schema check",
                )));
            }
            Err(err) => return Err(classify_index_error(err)),
        }
    }
    ensure_index_schema(&tx).map_err(classify_index_error)?;
    let entries = scan_manifests_for_index(archive_root).map_err(IndexOpenAttemptError::Fatal)?;
    populate_index_transaction(&tx, &entries).map_err(classify_index_error)?;
    clear_archive_staging_for_open(archive_root).map_err(IndexOpenAttemptError::Fatal)?;
    fs::create_dir_all(archive_root.join("staging")).map_err(|e| IndexOpenAttemptError::Fatal(e.into()))?;
    tx.commit().map_err(|e| classify_index_error(ArchiveError::from(e)))?;
    Ok(conn)
}

fn open_index_connection(path: &Path, memory_only: bool) -> Result<Connection, ArchiveError> {
    let conn = if memory_only { Connection::open_in_memory()? } else { Connection::open(path)? };
    conn.busy_timeout(INDEX_BUSY_TIMEOUT)?;
    conn.execute_batch(if memory_only {
        "PRAGMA temp_store=MEMORY; PRAGMA journal_mode=MEMORY;"
    } else {
        "PRAGMA journal_mode=WAL;"
    })?;
    Ok(conn)
}

fn ensure_index_schema(conn: &Connection) -> Result<(), ArchiveError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS manifests(digest TEXT PRIMARY KEY,source_run_id TEXT NOT NULL,organism_id TEXT NOT NULL,genome_id TEXT NOT NULL,is_life INTEGER NOT NULL,death_tick TEXT);\
         CREATE TABLE IF NOT EXISTS checkpoint_manifests(digest TEXT NOT NULL,source_run_id TEXT NOT NULL,retention TEXT NOT NULL,compressed_bytes INTEGER NOT NULL,manifest_digest TEXT NOT NULL,PRIMARY KEY(digest,manifest_digest));\
         CREATE INDEX IF NOT EXISTS checkpoint_manifests_by_run_retention ON checkpoint_manifests(source_run_id,retention);",
    )?;
    Ok(())
}

fn index_manifest_transaction(
    tx: &Transaction<'_>,
    digest: Blake3Digest,
    manifest: &CreatureArchiveManifest,
) -> Result<(), ArchiveError> {
    let hex = digest.to_string();
    tx.execute(
        "INSERT OR REPLACE INTO manifests(digest,source_run_id,organism_id,genome_id,is_life,death_tick) VALUES(?1,?2,?3,?4,?5,?6)",
        params![
            hex, manifest.genetic.source_run_id, manifest.genetic.organism_id.raw().to_string(),
            manifest.genetic.genome_id.raw().to_string(), i64::from(manifest.life.is_some()),
            manifest.life.as_ref().map(|l| l.death_tick.raw().to_string()),
        ],
    )?;
    if let Some(CreatureLifeArchiveRecord { checkpoint: ArchiveCheckpointDisposition::Stored(r), .. }) = &manifest.life
    {
        tx.execute(
            "INSERT OR REPLACE INTO checkpoint_manifests(digest,source_run_id,retention,compressed_bytes,manifest_digest) VALUES(?1,?2,?3,?4,?5)",
            params![r.digest.to_string(), manifest.genetic.source_run_id, retention_slug(r.retention), r.total_compressed_bytes, hex],
        )?;
    }
    Ok(())
}

pub(crate) fn write_content_addressed(
    staging_root: &Path,
    destination: &Path,
    bytes: &[u8],
) -> Result<bool, ArchiveError> {
    let canonical_staging = canonical_real_dir(staging_root, "content-addressed staging root")?;
    if destination.exists() {
        return if fs::read(destination)? == bytes {
            Ok(false)
        } else {
            Err(integrity(format!("content-addressed collision at {}", destination.display())))
        };
    }
    fs::create_dir_all(destination.parent().ok_or_else(|| integrity("archive destination has no parent"))?)?;
    let staged = canonical_staging.join(format!(
        "asset-{}-{}",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&staged)?;
    alife_storage::write_all(&staged, &mut file, bytes)?;
    file.sync_all()?;
    drop(file);
    match alife_storage::rename(&staged, destination) {
        Ok(()) => Ok(true),
        Err(_) if destination.exists() && fs::read(destination)? == bytes => {
            remove_exact_content_staging_file(&canonical_staging, &staged, bytes)?;
            Ok(false)
        }
        Err(e) => {
            let _ = remove_exact_content_staging_file(&canonical_staging, &staged, bytes);
            Err(e.into())
        }
    }
}

fn write_archive_content_addressed(
    archive_root: &Path,
    staging_root: &Path,
    dest: &Path,
    bytes: &[u8],
) -> Result<(), ArchiveError> {
    let archive_root = canonical_archive_root(archive_root)?;
    let checked_staging =
        require_real_dir(&archive_root, staging_root, "archive staging root must be a real directory")?;
    if checked_staging != archive_root.join("staging") {
        return Err(integrity("archive staging root must be a real directory"));
    }
    let checked_dest = checked_archive_path(&archive_root, dest)?;
    write_content_addressed(&checked_staging, &checked_dest.canonical_path, bytes).map(|_| ())
}

fn remove_exact_content_staging_file(
    staging_root: &Path,
    staged_path: &Path,
    expected_bytes: &[u8],
) -> Result<(), ArchiveError> {
    let live_staging = canonical_real_dir(staging_root, "content-addressed staging root")?;
    if staged_path.parent() != Some(live_staging.as_path()) {
        return Err(integrity(format!("preserved staging path outside its exact root {}", staged_path.display())));
    }
    let checked = checked_archive_path(&live_staging, staged_path)?;
    if !checked.existed {
        return Ok(());
    }
    let changed = || integrity(format!("preserved changed staging path {}", staged_path.display()));
    if checked.canonical_path != staged_path {
        return Err(changed());
    }
    let meta = fs::symlink_metadata(&checked.canonical_path)?;
    if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
        return Err(changed());
    }
    let current = fs::read(&checked.canonical_path)?;
    if current != expected_bytes || digest_bytes(&current) != digest_bytes(expected_bytes) {
        return Err(changed());
    }
    let checked = checked_archive_path(&live_staging, staged_path)?;
    if !checked.existed || checked.canonical_path != staged_path {
        return Err(changed());
    }
    alife_storage::remove_file(checked.canonical_path)?;
    Ok(())
}

fn validate_run_id(run_id: &str) -> Result<(), ArchiveError> {
    if run_id.trim().is_empty()
        || run_id.chars().count() > 96
        || !run_id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(integrity("source run id is not a bounded portable identifier"));
    }
    Ok(())
}

fn retention_slug(r: ArchiveCheckpointRetention) -> &'static str {
    match r {
        ArchiveCheckpointRetention::TemporaryPeak => "temporary-peak",
        ArchiveCheckpointRetention::AutomaticPermanent => "automatic-permanent",
        ArchiveCheckpointRetention::Pinned => "pinned",
    }
}

pub(crate) fn digest_bytes(bytes: &[u8]) -> Blake3Digest {
    Blake3Digest::from_bytes(*blake3::hash(bytes).as_bytes())
}

fn parse_digest_hex(value: &str) -> Result<Blake3Digest, ArchiveError> {
    value.parse().map_err(|_| integrity("invalid BLAKE3-256 archive digest"))
}
