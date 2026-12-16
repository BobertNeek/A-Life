use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Cursor, Read},
    path::{Component, Path},
    sync::atomic::Ordering,
};

use alife_core::{
    ArchiveCheckpointDisposition, Blake3Digest, BrainCapacityClass, BrainGenome, BrainScaleTier,
    CreatureArchiveManifest, FoundationWeightAsset, FounderCohortManifest, FounderIdentityRemap, FounderMode,
    FounderProvenance, FounderSelection, GenomeId, HomeostaticSnapshot, LanguageCodebookV1, LineageId, OrganismId,
    Tick, Validate, Vec3f, FOUNDER_COHORT_SCHEMA_VERSION,
};
use alife_world::persistence::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetPresence, CreatureMindSaveSummary, CreatureSaveState,
    GpuBrainSaveState, LearningTraceSaveSummary, PortableAssetDigest, PortableSaveFile, WeightLayerSaveSummary,
    P34_ASSET_MANIFEST_SCHEMA, P34_ASSET_MANIFEST_SCHEMA_VERSION,
};
use alife_world::{CreatureAppearanceGenome, WorldObjectKind};
use serde::{Deserialize, Serialize};

use super::{
    allocate_checkpoint_output, archive_metadata_is_reparse_point, checkpoint_decode_plan,
    decode_checkpoint_page_bounded, digest_bytes, digest_hex, integrity, write_content_addressed, ArchiveError,
    CheckpointDecodeBudget, CheckpointDecodePlan, LineageLibrary, TEMP_SEQUENCE,
};

const BUNDLE_MAGIC: &[u8; 8] = b"ALIFEBND";
const BUNDLE_VERSION: u16 = 1;
const DESCRIPTOR_PATH: &str = "bundle/descriptor.json";
const MAX_ENTRY_COUNT: usize = 65_536;
const MAX_ENTRY_BYTES: usize = 256 * 1024 * 1024;
const MAX_PATH_BYTES: usize = 512;
pub const MAX_BUNDLE_UNCOMPRESSED_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_COHORT_FOUNDERS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FounderBundleKind {
    Creature,
    Cohort,
}

impl FounderBundleKind {
    fn byte(self) -> u8 {
        match self {
            Self::Creature => 1,
            Self::Cohort => 2,
        }
    }
    fn from_byte(v: u8) -> Result<Self, ArchiveError> {
        match v {
            1 => Ok(Self::Creature),
            2 => Ok(Self::Cohort),
            _ => Err(integrity("unsupported bundle kind")),
        }
    }
    fn extension(self) -> &'static str {
        match self {
            Self::Creature => "alife-creature",
            Self::Cohort => "alife-cohort",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct BundleDescriptor {
    schema_version: u16,
    kind: FounderBundleKind,
    manifest_digests: Vec<Blake3Digest>,
}

#[derive(Debug, Deserialize)]
struct ArchivedGpuCheckpointEnvelope {
    save_state: GpuBrainSaveState,
    manifest_entries: Vec<AssetManifestEntry>,
    checkpoint_digest: [u64; 4],
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BundleEntry {
    path: String,
    digest: Blake3Digest,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleImportReceipt {
    pub kind: FounderBundleKind,
    pub manifest_digests: Vec<Blake3Digest>,
    pub imported_entry_count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedFounder {
    pub selection: FounderSelection,
    pub manifest: CreatureArchiveManifest,
    pub genome: BrainGenome,
    pub foundation_bytes: Option<Vec<u8>>,
    pub learned_checkpoint_bytes: Option<Vec<u8>>,
    pub gpu_checkpoint: Option<ResolvedGpuFounderCheckpoint>,
    pub provenance: FounderProvenance,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedGpuFounderCheckpoint {
    pub save_state: GpuBrainSaveState,
    pub manifest_entries: Vec<AssetManifestEntry>,
    pub checkpoint_digest: [u64; 4],
    pub assets: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedFounderCohort {
    pub manifest: FounderCohortManifest,
    pub founders: Vec<ResolvedFounder>,
}

fn read_verified_gpu_asset(root: &Path, entry: &AssetManifestEntry) -> Result<Vec<u8>, ArchiveError> {
    validate_entry_path(&entry.relative_path)?;
    let bytes = fs::read(root.join(&entry.relative_path))?;
    if entry.size_bytes.is_some_and(|s| s != bytes.len() as u64)
        || PortableAssetDigest::for_bytes(&bytes) != entry.digest
    {
        return Err(integrity("GPU checkpoint asset digest mismatch"));
    }
    Ok(bytes)
}

impl LineageLibrary {
    pub fn export_creature_bundle(
        &self,
        manifest_digest: Blake3Digest,
        destination: impl AsRef<Path>,
    ) -> Result<(), ArchiveError> {
        self.export_bundle(FounderBundleKind::Creature, &[manifest_digest], destination.as_ref())
    }

    pub fn export_cohort_bundle(
        &self,
        manifest_digests: &[Blake3Digest],
        destination: impl AsRef<Path>,
    ) -> Result<(), ArchiveError> {
        self.export_bundle(FounderBundleKind::Cohort, manifest_digests, destination.as_ref())
    }

    fn export_bundle(
        &self,
        kind: FounderBundleKind,
        manifest_digests: &[Blake3Digest],
        destination: &Path,
    ) -> Result<(), ArchiveError> {
        validate_bundle_destination(destination, kind)?;
        if manifest_digests.is_empty()
            || manifest_digests.len() > MAX_COHORT_FOUNDERS
            || (kind == FounderBundleKind::Creature && manifest_digests.len() != 1)
        {
            return Err(integrity("bundle has an invalid founder count"));
        }
        let mut selected = manifest_digests.to_vec();
        selected.sort();
        selected.dedup();
        if selected.len() != manifest_digests.len() {
            return Err(integrity("bundle contains duplicate founder manifests"));
        }

        let descriptor = BundleDescriptor { schema_version: BUNDLE_VERSION, kind, manifest_digests: selected };
        let mut entries = BTreeMap::from([(DESCRIPTOR_PATH.to_string(), serde_json::to_vec(&descriptor)?)]);
        for &digest in &descriptor.manifest_digests {
            self.collect_manifest_entries(digest, &mut entries)?;
        }
        let entries: Vec<_> = entries
            .into_iter()
            .map(|(path, bytes)| BundleEntry { digest: digest_bytes(&bytes), path, bytes })
            .collect();
        let compressed = zstd::stream::encode_all(encode_bundle(kind, &entries)?.as_slice(), 3)?;
        let staging = self.config.root.join("staging").join(format!(
            "bundle-{}-{}-{}.tmp",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed),
            kind.byte()
        ));
        alife_storage::write(&staging, compressed)?;
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        alife_storage::rename(&staging, destination).map_err(|e| {
            let _ = alife_storage::remove_file(staging);
            e.into()
        })
    }

    fn collect_manifest_entries(
        &self,
        digest: Blake3Digest,
        entries: &mut BTreeMap<String, Vec<u8>>,
    ) -> Result<(), ArchiveError> {
        let manifest_path = format!("manifests/{}.json", digest_hex(digest));
        let manifest_bytes = fs::read(self.config.root.join(&manifest_path))?;
        if digest_bytes(&manifest_bytes) != digest {
            return Err(integrity("creature manifest digest mismatch"));
        }
        let manifest: CreatureArchiveManifest = serde_json::from_slice(&manifest_bytes)?;
        manifest.validate_contract()?;
        entries.insert(manifest_path, manifest_bytes);
        if let Some(prev) = manifest.previous_manifest_digest {
            self.collect_manifest_entries(prev, entries)?;
        }
        let assets = [
            Some(&manifest.genetic.genome_asset),
            manifest.genetic.foundation_asset.as_ref(),
            manifest.genetic.composite_genome_asset.as_ref(),
            manifest.life.as_ref().map(|l| &l.statistics_asset),
        ];
        if let Some(life) = &manifest.life {
            if let ArchiveCheckpointDisposition::Stored(cp) = &life.checkpoint {
                let cp_root = format!("checkpoints/{}", digest_hex(cp.digest));
                for (i, page) in cp.pages.iter().enumerate() {
                    let path = format!("{cp_root}/{i:08}-{}.zst", digest_hex(page.digest));
                    let bytes = fs::read(self.config.root.join(&path))?;
                    if bytes.len() != page.compressed_bytes as usize || digest_bytes(&bytes) != page.digest {
                        return Err(integrity("learned checkpoint page digest mismatch"));
                    }
                    entries.insert(path, bytes);
                }
                let cp_bytes = self.read_checkpoint(cp)?;
                if let Ok(env) = serde_json::from_slice::<ArchivedGpuCheckpointEnvelope>(&cp_bytes) {
                    validate_checkpoint_envelope(&env)?;
                    for entry in env.manifest_entries {
                        let bytes = read_verified_gpu_asset(&self.config.root, &entry)?;
                        entries.insert(entry.relative_path, bytes);
                    }
                }
            }
        }
        for asset in assets.into_iter().flatten() {
            let path = format!("assets/{}/payload.bin", digest_hex(asset.digest));
            let bytes = fs::read(self.config.root.join(&path))?;
            if bytes.len() as u64 != asset.size_bytes || digest_bytes(&bytes) != asset.digest {
                return Err(integrity("archive asset digest mismatch"));
            }
            entries.insert(path, bytes);
        }
        Ok(())
    }

    pub fn import_bundle(&mut self, source: impl AsRef<Path>) -> Result<BundleImportReceipt, ArchiveError> {
        let source = source.as_ref();
        let compressed = fs::read(source)?;
        let mut decoder = zstd::stream::read::Decoder::new(compressed.as_slice())?;
        let mut encoded = Vec::new();
        decoder.by_ref().take((MAX_BUNDLE_UNCOMPRESSED_BYTES + 1) as u64).read_to_end(&mut encoded)?;
        if encoded.len() > MAX_BUNDLE_UNCOMPRESSED_BYTES {
            return Err(integrity("bundle exceeds size limit"));
        }
        let (kind, entries) = decode_bundle(&encoded)?;
        validate_bundle_destination(source, kind)?;
        let desc_entry = entries
            .iter()
            .find(|e| e.path == DESCRIPTOR_PATH)
            .ok_or_else(|| integrity("bundle descriptor is missing"))?;
        let descriptor: BundleDescriptor = serde_json::from_slice(&desc_entry.bytes)?;
        if descriptor.schema_version != BUNDLE_VERSION || descriptor.kind != kind {
            return Err(integrity("bundle descriptor is incompatible"));
        }
        validate_bundle_graph(&entries, &descriptor)?;

        let mut created_files = Vec::new();
        let staging = self.config.root.join("staging");
        let publish = (|| -> Result<(), ArchiveError> {
            for (i, entry) in entries.iter().enumerate().filter(|(_, e)| e.path != DESCRIPTOR_PATH) {
                let dest = self.config.root.join(&entry.path);
                if write_content_addressed(&staging, &dest, &entry.bytes)? {
                    created_files.push((dest, i));
                }
            }
            self.rebuild_index()
        })();
        if let Err(op) = publish {
            return Err(match rollback_bundle_import(&created_files, &entries).err() {
                Some(cleanup) => integrity(format!("{op}; bundle import rollback failed: {cleanup}")),
                None => op,
            });
        }
        Ok(BundleImportReceipt {
            kind,
            manifest_digests: descriptor.manifest_digests,
            imported_entry_count: u32::try_from(entries.len()).map_err(|_| integrity("too many bundle entries"))?,
        })
    }

    pub fn resolve_founder_cohort(
        &self,
        target_save_id: impl Into<String>,
        deterministic_seed: u64,
        selections: &[FounderSelection],
    ) -> Result<ResolvedFounderCohort, ArchiveError> {
        if deterministic_seed == 0 || selections.is_empty() || selections.len() > MAX_COHORT_FOUNDERS {
            return Err(integrity("invalid founder cohort"));
        }
        let mut founders = Vec::with_capacity(selections.len());
        let mut provenances = Vec::with_capacity(selections.len());
        for (index, selection) in selections.iter().enumerate() {
            selection.validate_contract()?;
            let manifest = self.load_manifest(selection.source_manifest_digest)?;
            validate_supported_manifest(&manifest)?;
            let genome: BrainGenome =
                serde_json::from_slice(&self.read_archive_asset(&manifest.genetic.genome_asset)?)?;
            genome.validate_contract()?;
            if genome.id != manifest.genetic.genome_id || genome.brain_class_id != manifest.genetic.brain_class_id {
                return Err(integrity("genome identity does not match archive manifest"));
            }
            if matches!(selection.mode, FounderMode::GeneticOffspring { .. }) {
                return Err(integrity(
                    "genetic offspring require composite reproduction; archived brain-only offspring are unsupported",
                ));
            }
            let foundation_bytes =
                manifest.genetic.foundation_asset.as_ref().map(|a| self.read_archive_asset(a)).transpose()?;
            if let Some(bytes) = &foundation_bytes {
                if Some(FoundationWeightAsset::decode_canonical(bytes)?.digest())
                    != manifest.genetic.foundation_payload_digest
                {
                    return Err(integrity("foundation digest does not match archive manifest"));
                }
            }
            let learned_checkpoint_bytes = match selection.mode {
                FounderMode::MindStateClone { checkpoint_digest } => {
                    let cp = manifest
                        .life
                        .as_ref()
                        .and_then(|l| match &l.checkpoint {
                            ArchiveCheckpointDisposition::Stored(r) => Some(r),
                            _ => None,
                        })
                        .ok_or_else(|| integrity("mind-state clone requires a stored learned checkpoint"))?;
                    if cp.digest != checkpoint_digest {
                        return Err(integrity("selected checkpoint does not match archive manifest"));
                    }
                    Some(self.read_checkpoint(cp)?)
                }
                _ => None,
            };
            let gpu_checkpoint = match learned_checkpoint_bytes.as_deref() {
                Some(bytes) => {
                    let env: ArchivedGpuCheckpointEnvelope = serde_json::from_slice(bytes)
                        .map_err(|_| integrity("mind-state clone requires a GPU checkpoint envelope"))?;
                    validate_checkpoint_envelope(&env)?;
                    if env.save_state.organism_id != manifest.genetic.organism_id {
                        return Err(integrity("GPU checkpoint identity does not match archive manifest"));
                    }
                    let assets = env
                        .manifest_entries
                        .iter()
                        .map(|e| read_verified_gpu_asset(&self.config.root, e))
                        .collect::<Result<Vec<_>, _>>()?;
                    Some(ResolvedGpuFounderCheckpoint {
                        save_state: env.save_state,
                        manifest_entries: env.manifest_entries,
                        checkpoint_digest: env.checkpoint_digest,
                        assets,
                    })
                }
                None => None,
            };
            let provenance = FounderProvenance {
                source_run_id: manifest.genetic.source_run_id.clone(),
                source_manifest_digest: selection.source_manifest_digest,
                source_checkpoint_digest: learned_checkpoint_bytes.as_deref().map(digest_bytes),
                mode: selection.mode,
                remap: deterministic_remap(deterministic_seed, index as u64, &manifest)?,
            };
            provenance.validate_contract()?;
            provenances.push(provenance.clone());
            founders.push(ResolvedFounder {
                selection: selection.clone(),
                manifest,
                genome,
                foundation_bytes,
                learned_checkpoint_bytes,
                gpu_checkpoint,
                provenance,
            });
        }
        let manifest = FounderCohortManifest {
            schema_version: FOUNDER_COHORT_SCHEMA_VERSION,
            target_save_id: target_save_id.into(),
            deterministic_seed,
            founders: provenances,
        };
        manifest.validate_contract()?;
        Ok(ResolvedFounderCohort { manifest, founders })
    }

    pub fn create_new_save_from_founders(
        &self,
        mut base_save: PortableSaveFile,
        asset_root: impl AsRef<Path>,
        cohort: &ResolvedFounderCohort,
    ) -> Result<PortableSaveFile, ArchiveError> {
        cohort.manifest.validate_contract()?;
        let asset_root = asset_root.as_ref();
        if base_save.save_id != cohort.manifest.target_save_id
            || base_save.deterministic_seed != cohort.manifest.deterministic_seed
            || !base_save.creatures.is_empty()
        {
            return Err(integrity("founder save requires a matching empty base world"));
        }
        let mut world =
            base_save.restore_headless_world().map_err(|e| integrity(format!("invalid founder base world: {e}")))?;
        if world.object_snapshots().iter().any(|o| o.kind == WorldObjectKind::Agent) {
            return Err(integrity("founder base world already contains creatures"));
        }
        let staging = FounderStagingDirectory::create(asset_root)?;
        add_save_asset(
            &mut base_save.assets,
            asset_root,
            staging.path(),
            "founder.cohort",
            "founders/cohort.json",
            &serde_json::to_vec_pretty(&cohort.manifest)?,
            "cross-save founder provenance",
        )?;

        let founder_tier = cohort
            .founders
            .first()
            .ok_or_else(|| integrity("founder cohort is empty"))
            .and_then(|f| tier_for_class(f.manifest.genetic.brain_class_id))?;
        if cohort.founders.iter().any(|f| tier_for_class(f.manifest.genetic.brain_class_id).ok() != Some(founder_tier))
        {
            return Err(integrity("one save cannot mix founder brain classes"));
        }
        base_save.config.brain_class = founder_tier;

        for (index, founder) in cohort.founders.iter().enumerate() {
            if cohort.manifest.founders.get(index) != Some(&founder.provenance) {
                return Err(integrity("resolved founder order differs from cohort provenance"));
            }
            let target = &founder.provenance.remap;
            world.spawn_social_agent(
                &format!("founder-{:016x}", target.target_name_id),
                target.target_organism_id,
                safe_founder_position(&world, index)?,
                0.0,
            )?;
            founder.genome.validate_contract()?;
            let genome_bytes = serde_json::to_vec(&founder.genome)?;
            add_save_asset(
                &mut base_save.assets,
                asset_root,
                staging.path(),
                &format!("founder.{index}.genome"),
                &format!("founders/{index:04}/genome.json"),
                &genome_bytes,
                "immutable founder genetic content",
            )?;
            if let Some(foundation) = &founder.foundation_bytes {
                add_save_asset(
                    &mut base_save.assets,
                    asset_root,
                    staging.path(),
                    &format!("founder.{index}.foundation"),
                    &format!("founders/{index:04}/foundation.alife-foundation"),
                    foundation,
                    "founder foundation",
                )?;
            }
            if let Some(cp) = &founder.gpu_checkpoint {
                for (entry, bytes) in cp.manifest_entries.iter().zip(&cp.assets) {
                    copy_manifest_asset(&mut base_save.assets, asset_root, staging.path(), entry, bytes)?;
                }
            }
            let tick = base_save.world.tick;
            base_save.creatures.push(CreatureSaveState {
                organism_id: target.target_organism_id,
                genome_id: target.target_genome_id,
                brain_class: founder_tier,
                development_tick: Tick::ZERO,
                appearance: CreatureAppearanceGenome::founder_for_species(
                    (index % 12) as u8,
                    cohort.manifest.deterministic_seed ^ target.target_organism_id.raw(),
                ),
                mind: CreatureMindSaveSummary {
                    tick,
                    homeostasis: HomeostaticSnapshot::baseline(tick),
                    memory_record_count: 0,
                    memory_source_ids: Vec::new(),
                    concept_count: 0,
                    edge_count: 0,
                    simplex_count: 0,
                    unresolved_gap_count: 0,
                    sleep_state_label: "awake".to_string(),
                    diagnostics: vec![format!(
                        "founder:{}",
                        match founder.selection.mode {
                            FounderMode::GeneticFounder => "genetic",
                            FounderMode::MindStateClone { .. } => "mind-clone",
                            FounderMode::GeneticOffspring { .. } => "genetic-offspring",
                        }
                    )],
                },
                weights: WeightLayerSaveSummary {
                    generated_weight_asset_id: None,
                    genetic_fixed_digest: PortableAssetDigest::for_bytes(&genome_bytes).0,
                    genetic_layer_mutable: false,
                    lifetime_consolidated_entries: 0,
                    h_operational_entries: 0,
                    h_shadow_entries: 0,
                },
                learning: LearningTraceSaveSummary {
                    lifetime_learning_enabled: true,
                    lamarckian_mode_enabled: false,
                    last_consolidated_tick: None,
                },
                composite_genetics: None,
                lifetime_state_asset: None,
                gpu_brain: None,
            });
        }
        base_save
            .replace_headless_world_snapshot(&world)
            .map_err(|e| integrity(format!("invalid founder world: {e}")))?;
        base_save.gpu_runtime = None;
        base_save.generated_weight_asset_refs.clear();
        base_save.adapter_remap.entries.clear();
        base_save.validate_with_asset_root(asset_root).map_err(|e| integrity(format!("invalid founder save: {e}")))?;
        Ok(base_save)
    }
}

struct FounderStagingDirectory {
    path: std::path::PathBuf,
}
impl FounderStagingDirectory {
    fn create(root: &Path) -> Result<Self, ArchiveError> {
        fs::create_dir_all(root)?;
        for _ in 0..128 {
            let path = root.join(format!(
                ".founder-staging-{}-{}",
                std::process::id(),
                TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Err(integrity("could not allocate a unique founder staging directory"))
    }
    fn path(&self) -> &Path {
        &self.path
    }
}
impl Drop for FounderStagingDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.path);
    }
}

fn rollback_bundle_import(
    created_files: &[(std::path::PathBuf, usize)],
    entries: &[BundleEntry],
) -> Result<(), ArchiveError> {
    let mut failures = Vec::new();
    for (path, entry_index) in created_files.iter().rev() {
        let entry = entries.get(*entry_index).ok_or_else(|| integrity("bundle import rollback entry is missing"))?;
        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                failures.push(format!("could not inspect {}: {e}", path.display()));
                continue;
            }
        };
        if archive_metadata_is_reparse_point(&meta) || !meta.is_file() {
            failures.push(format!("preserved changed import path {}", path.display()));
            continue;
        }
        match fs::read(path) {
            Ok(cur) if cur == entry.bytes && digest_bytes(&cur) == entry.digest => {
                if let Err(e) = alife_storage::remove_file(path) {
                    if e.kind() != std::io::ErrorKind::NotFound {
                        failures.push(format!("could not remove {}: {e}", path.display()));
                    }
                }
            }
            Ok(_) => failures.push(format!("preserved changed import path {}", path.display())),
            Err(e) => failures.push(format!("could not read {}: {e}", path.display())),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(integrity(failures.join("; ")))
    }
}

fn tier_for_class(class_id: alife_core::BrainClassId) -> Result<BrainScaleTier, ArchiveError> {
    match class_id {
        BrainCapacityClass::N512_ID => Ok(BrainScaleTier::Nano512),
        BrainCapacityClass::N1024_ID => Ok(BrainScaleTier::Small1024),
        BrainCapacityClass::N2048_ID => Ok(BrainScaleTier::Standard2048),
        _ => Err(integrity("unsupported founder brain class")),
    }
}

fn safe_founder_position(world: &alife_world::HeadlessWorld, founder_index: usize) -> Result<Vec3f, ArchiveError> {
    let objects = world.object_snapshots();
    for offset in 0..4096_usize {
        let slot = founder_index.saturating_add(offset);
        let c = Vec3f::new((slot % 32) as f32 * 3.0, 0.0, (slot / 32) as f32 * 3.0);
        let safe = objects.iter().all(|o| {
            if o.consumed {
                return true;
            }
            let (dx, dy, dz) = (o.position.x - c.x, o.position.y - c.y, o.position.z - c.z);
            let clearance = match o.kind {
                WorldObjectKind::Hazard => 4.0,
                WorldObjectKind::Obstacle => o.radius.max(1.0) + 1.0,
                WorldObjectKind::Agent => 2.0,
                _ => 1.0,
            };
            dx * dx + dy * dy + dz * dz > clearance * clearance
        });
        if safe {
            return Ok(c);
        }
    }
    Err(integrity("no safe founder position is available"))
}

fn add_save_asset(
    manifest: &mut AssetManifest,
    root: &Path,
    staging: &Path,
    asset_id: &str,
    relative_path: &str,
    bytes: &[u8],
    provenance: &str,
) -> Result<(), ArchiveError> {
    validate_entry_path(relative_path)?;
    write_content_addressed(staging, &root.join(relative_path), bytes)?;
    merge_save_asset_entry(
        manifest,
        AssetManifestEntry {
            asset_id: asset_id.to_string(),
            kind: AssetKind::Other,
            relative_path: relative_path.to_string(),
            digest: PortableAssetDigest::for_bytes(bytes),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(bytes.len() as u64),
            provenance: Some(provenance.to_string()),
        },
    )
}

fn copy_manifest_asset(
    manifest: &mut AssetManifest,
    root: &Path,
    staging: &Path,
    entry: &AssetManifestEntry,
    bytes: &[u8],
) -> Result<(), ArchiveError> {
    validate_entry_path(&entry.relative_path)?;
    if entry.size_bytes.is_some_and(|s| s != bytes.len() as u64)
        || PortableAssetDigest::for_bytes(bytes) != entry.digest
    {
        return Err(integrity("founder checkpoint asset digest mismatch"));
    }
    write_content_addressed(staging, &root.join(&entry.relative_path), bytes)?;
    merge_save_asset_entry(manifest, entry.clone())
}

fn merge_save_asset_entry(manifest: &mut AssetManifest, entry: AssetManifestEntry) -> Result<(), ArchiveError> {
    if let Some(ex) = manifest.entries.iter().find(|e| e.asset_id == entry.asset_id) {
        return if ex == &entry { Ok(()) } else { Err(integrity("founder save asset id collision")) };
    }
    manifest.entries.push(entry);
    Ok(())
}

fn validate_supported_manifest(manifest: &CreatureArchiveManifest) -> Result<(), ArchiveError> {
    manifest.validate_contract()?;
    BrainCapacityClass::production_for_id(manifest.genetic.brain_class_id)?;
    let lang = LanguageCodebookV1::canonical();
    if manifest.genetic.language_codebook_id != lang.id()
        || manifest.genetic.language_codebook_digest != lang.canonical_digest()
    {
        return Err(integrity("unsupported language codebook"));
    }
    Ok(())
}

fn deterministic_remap(
    seed: u64,
    index: u64,
    manifest: &CreatureArchiveManifest,
) -> Result<FounderIdentityRemap, ArchiveError> {
    let lane = |label: &[u8]| {
        let mut h = blake3::Hasher::new();
        h.update(b"alife-founder-remap-v1");
        h.update(&seed.to_le_bytes());
        h.update(&index.to_le_bytes());
        h.update(label);
        u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap()).max(1)
    };
    let value = FounderIdentityRemap {
        source_organism_id: manifest.genetic.organism_id,
        source_genome_id: manifest.genetic.genome_id,
        source_lineage_id: manifest.genetic.lineage_id,
        target_organism_id: OrganismId(lane(b"organism")),
        target_genome_id: GenomeId(lane(b"genome")),
        target_lineage_id: LineageId(lane(b"lineage")),
        target_name_id: lane(b"name"),
        target_social_id: lane(b"social"),
    };
    value.validate_contract()?;
    Ok(value)
}

fn validate_bundle_graph(entries: &[BundleEntry], descriptor: &BundleDescriptor) -> Result<(), ArchiveError> {
    if descriptor.manifest_digests.is_empty()
        || descriptor.manifest_digests.len() > MAX_COHORT_FOUNDERS
        || (descriptor.kind == FounderBundleKind::Creature && descriptor.manifest_digests.len() != 1)
    {
        return Err(integrity("bundle descriptor has invalid founder count"));
    }
    if !descriptor.manifest_digests.windows(2).all(|p| p[0] < p[1]) {
        return Err(integrity("bundle descriptor founder manifests are not unique and ordered"));
    }
    let map: BTreeMap<&str, &BundleEntry> = entries.iter().map(|e| (e.path.as_str(), e)).collect();
    let mut referenced = BTreeSet::from([DESCRIPTOR_PATH.to_string()]);
    let mut budget =
        CheckpointDecodeBudget::new(MAX_BUNDLE_UNCOMPRESSED_BYTES as u64, MAX_BUNDLE_UNCOMPRESSED_BYTES as u64);
    for &selected in &descriptor.manifest_digests {
        validate_manifest_graph(selected, &map, &mut referenced, &mut budget)?;
    }
    if referenced.len() != entries.len() || entries.iter().any(|e| !referenced.contains(&e.path)) {
        return Err(integrity("bundle contains unreferenced entries"));
    }
    Ok(())
}

fn validate_manifest_graph(
    expected_digest: Blake3Digest,
    entries: &BTreeMap<&str, &BundleEntry>,
    referenced: &mut BTreeSet<String>,
    budget: &mut CheckpointDecodeBudget,
) -> Result<(), ArchiveError> {
    let manifest_path = format!("manifests/{}.json", digest_hex(expected_digest));
    let entry =
        entries.get(manifest_path.as_str()).ok_or_else(|| integrity("selected creature manifest is missing"))?;
    if entry.digest != expected_digest {
        return Err(integrity("bundle manifest path does not match its content digest"));
    }
    if !referenced.insert(manifest_path) {
        return Ok(());
    }
    let manifest: CreatureArchiveManifest = serde_json::from_slice(&entry.bytes)?;
    validate_supported_manifest(&manifest)?;
    for asset in [
        Some(&manifest.genetic.genome_asset),
        manifest.genetic.composite_genome_asset.as_ref(),
        manifest.genetic.foundation_asset.as_ref(),
        manifest.life.as_ref().map(|l| &l.statistics_asset),
    ]
    .into_iter()
    .flatten()
    {
        let path = format!("assets/{}/payload.bin", digest_hex(asset.digest));
        let actual = entries.get(path.as_str()).ok_or_else(|| integrity("bundle asset is missing"))?;
        if actual.bytes.len() as u64 != asset.size_bytes || actual.digest != asset.digest {
            return Err(integrity("bundle asset does not match its manifest"));
        }
        referenced.insert(path);
    }
    if let Some(prev) = manifest.previous_manifest_digest {
        validate_manifest_graph(prev, entries, referenced, budget)?;
    }
    if let Some(ArchiveCheckpointDisposition::Stored(cp)) = manifest.life.as_ref().map(|l| &l.checkpoint) {
        let plan = checkpoint_decode_plan(cp)?;
        let cp_hex = digest_hex(cp.digest);
        for (i, page) in cp.pages.iter().enumerate() {
            let path = format!("checkpoints/{cp_hex}/{i:08}-{}.zst", digest_hex(page.digest));
            let actual = entries.get(path.as_str()).ok_or_else(|| integrity("checkpoint page is missing"))?;
            if actual.bytes.len() != page.compressed_bytes as usize || actual.digest != page.digest {
                return Err(integrity("checkpoint page does not match its manifest"));
            }
            referenced.insert(path);
        }
        let cp_bytes = decode_checkpoint_from_entries(cp, &cp_hex, plan, entries, budget)?;
        if let Ok(env) = serde_json::from_slice::<ArchivedGpuCheckpointEnvelope>(&cp_bytes) {
            validate_checkpoint_envelope(&env)?;
            for asset in &env.manifest_entries {
                validate_entry_path(&asset.relative_path)?;
                let actual = entries
                    .get(asset.relative_path.as_str())
                    .ok_or_else(|| integrity("GPU checkpoint asset is missing"))?;
                if asset.size_bytes.is_some_and(|s| s != actual.bytes.len() as u64)
                    || PortableAssetDigest::for_bytes(&actual.bytes) != asset.digest
                {
                    return Err(integrity("GPU checkpoint asset does not match its manifest"));
                }
                referenced.insert(asset.relative_path.clone());
            }
        }
    }
    Ok(())
}

fn validate_checkpoint_envelope(env: &ArchivedGpuCheckpointEnvelope) -> Result<(), ArchiveError> {
    if env.checkpoint_digest == [0; 4] || env.manifest_entries.is_empty() {
        return Err(integrity("GPU checkpoint envelope is incomplete"));
    }
    env.save_state.validate().map_err(|e| integrity(format!("invalid GPU checkpoint: {e}")))?;
    let manifest = AssetManifest {
        schema: P34_ASSET_MANIFEST_SCHEMA.to_string(),
        schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
        entries: env.manifest_entries.clone(),
    };
    env.save_state.validate_asset_manifest(&manifest).map_err(|e| integrity(format!("invalid GPU checkpoint: {e}")))
}

fn decode_checkpoint_from_entries(
    cp: &alife_core::ArchiveCheckpointRef,
    cp_hex: &str,
    plan: CheckpointDecodePlan,
    entries: &BTreeMap<&str, &BundleEntry>,
    budget: &mut CheckpointDecodeBudget,
) -> Result<Vec<u8>, ArchiveError> {
    budget.charge(plan)?;
    let mut out = allocate_checkpoint_output(plan)?;
    for (i, page) in cp.pages.iter().enumerate() {
        let path = format!("checkpoints/{cp_hex}/{i:08}-{}.zst", digest_hex(page.digest));
        let entry = entries.get(path.as_str()).ok_or_else(|| integrity("checkpoint page is missing"))?;
        out.extend_from_slice(&decode_checkpoint_page_bounded(&entry.bytes, page)?);
    }
    if out.len() != plan.output_capacity || digest_bytes(&out) != cp.digest {
        return Err(integrity("learned checkpoint digest mismatch"));
    }
    Ok(out)
}

fn validate_bundle_destination(path: &Path, kind: FounderBundleKind) -> Result<(), ArchiveError> {
    if path.extension().and_then(|v| v.to_str()) != Some(kind.extension()) {
        return Err(integrity(format!("bundle must use .{} extension", kind.extension())));
    }
    Ok(())
}

fn validate_entry_path(path: &str) -> Result<(), ArchiveError> {
    if path.is_empty()
        || path.len() > MAX_PATH_BYTES
        || path.contains('\\')
        || Path::new(path).components().any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(integrity("unsafe bundle path"));
    }
    Ok(())
}

fn encode_bundle(kind: FounderBundleKind, entries: &[BundleEntry]) -> Result<Vec<u8>, ArchiveError> {
    if entries.is_empty() || entries.len() > MAX_ENTRY_COUNT {
        return Err(integrity("invalid bundle entry count"));
    }
    let mut out = Vec::new();
    out.extend_from_slice(BUNDLE_MAGIC);
    out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
    out.push(kind.byte());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    let mut paths = BTreeSet::new();
    for e in entries {
        validate_entry_path(&e.path)?;
        if e.bytes.is_empty()
            || e.bytes.len() > MAX_ENTRY_BYTES
            || digest_bytes(&e.bytes) != e.digest
            || !paths.insert(e.path.as_str())
        {
            return Err(integrity("invalid bundle entry"));
        }
        let pb = e.path.as_bytes();
        out.extend_from_slice(&(pb.len() as u16).to_le_bytes());
        out.extend_from_slice(pb);
        out.extend_from_slice(&(e.bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(e.digest.bytes());
        out.extend_from_slice(&e.bytes);
        if out.len() > MAX_BUNDLE_UNCOMPRESSED_BYTES {
            return Err(integrity("bundle exceeds size limit"));
        }
    }
    Ok(out)
}

macro_rules! read_le {
    ($c:expr, $t:ty) => {{
        let mut b = [0_u8; std::mem::size_of::<$t>()];
        $c.read_exact(&mut b)?;
        <$t>::from_le_bytes(b)
    }};
}

fn decode_bundle(bytes: &[u8]) -> Result<(FounderBundleKind, Vec<BundleEntry>), ArchiveError> {
    let mut cursor = Cursor::new(bytes);
    let mut magic = [0_u8; 8];
    cursor.read_exact(&mut magic)?;
    if &magic != BUNDLE_MAGIC || read_le!(cursor, u16) != BUNDLE_VERSION {
        return Err(integrity("unsupported bundle format"));
    }
    let kind = FounderBundleKind::from_byte(read_le!(cursor, u8))?;
    let entry_count = read_le!(cursor, u32) as usize;
    if entry_count == 0 || entry_count > MAX_ENTRY_COUNT {
        return Err(integrity("invalid bundle entry count"));
    }
    let mut paths = BTreeSet::new();
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let path_len = read_le!(cursor, u16) as usize;
        if path_len == 0 || path_len > MAX_PATH_BYTES {
            return Err(integrity("unsafe bundle path"));
        }
        let mut path_bytes = vec![0_u8; path_len];
        cursor.read_exact(&mut path_bytes)?;
        let path = String::from_utf8(path_bytes).map_err(|_| integrity("bundle path is not UTF-8"))?;
        validate_entry_path(&path)?;
        if !paths.insert(path.clone()) {
            return Err(integrity("duplicate bundle path"));
        }
        let content_len = usize::try_from(read_le!(cursor, u64)).map_err(|_| integrity("bundle entry is oversized"))?;
        if content_len == 0 || content_len > MAX_ENTRY_BYTES {
            return Err(integrity("bundle entry is oversized"));
        }
        let mut digest = [0_u8; 32];
        cursor.read_exact(&mut digest)?;
        let mut content = vec![0_u8; content_len];
        cursor.read_exact(&mut content)?;
        let digest = Blake3Digest::from_bytes(digest);
        if digest_bytes(&content) != digest {
            return Err(integrity("bundle entry digest mismatch"));
        }
        entries.push(BundleEntry { path, digest, bytes: content });
    }
    if cursor.position() != bytes.len() as u64 {
        return Err(integrity("bundle has trailing data"));
    }
    Ok((kind, entries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GeneticArchiveInput, LifeArchiveInput, LineageLibraryConfig};
    use alife_core::{
        ArchiveCheckpointRetention, BrainCapacityClass, BrainGenome, DevelopmentState, FounderMode, FounderSelection,
        NormalizedScalar, OrganismId, PassiveLifeStatistics, PhenotypeCompiler, SensorProfile, Tick,
    };
    use std::{fs, path::PathBuf, time::SystemTime};

    fn temp_root(label: &str) -> PathBuf {
        let nonce = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("alife-founder-bundle-{label}-{}-{nonce}", std::process::id()))
    }

    fn archive_birth_for(lib: &mut LineageLibrary, run_id: &str, org: u64) -> Blake3Digest {
        let cap = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
        let genome = BrainGenome::scaffold(1000 + org, cap.id());
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.25).unwrap());
        let phen = PhenotypeCompiler::compile(&genome, &cap, &dev, SensorProfile::GroundedObjectSlotsV1).unwrap();
        lib.archive_birth(GeneticArchiveInput {
            source_run_id: run_id,
            organism_id: OrganismId(org),
            birth_tick: Tick::ZERO,
            genome: &genome,
            phenotype: &phen,
            foundation_asset_bytes: None,
        })
        .unwrap()
    }

    fn archive_fixture(root: &Path, org: u64, learned: bool) -> (LineageLibrary, Blake3Digest, Option<Blake3Digest>) {
        let mut lib = LineageLibrary::open(LineageLibraryConfig::profile_default(root)).unwrap();
        let birth = archive_birth_for(&mut lib, "founder-source", org);
        if !learned {
            return (lib, birth, None);
        }
        let cp = format!("durable-learned-founder-{org}").into_bytes();
        let mut stats = PassiveLifeStatistics::new(OrganismId(org), Tick::ZERO).unwrap();
        stats.finalize(Tick(80), "fixture retirement").unwrap();
        let ret = lib
            .archive_life(LifeArchiveInput {
                birth_manifest_digest: birth,
                death_tick: Tick(80),
                final_experience_sequence: None,
                statistics_bytes: &serde_json::to_vec(&stats).unwrap(),
                learned_checkpoint_bytes: Some(&cp),
                checkpoint_retention: ArchiveCheckpointRetention::Pinned,
            })
            .unwrap();
        (lib, ret.committed_manifest_digest, ret.learned_checkpoint_digest)
    }

    #[test]
    fn creature_bundle_round_trip_and_founder_modes_are_explicit() {
        let (src_root, imp_root, bundle) = (
            temp_root("roundtrip-source"),
            temp_root("roundtrip-import"),
            temp_root("roundtrip-bundle").with_extension("alife-creature"),
        );
        let (source, digest, cp_digest) = archive_fixture(&src_root, 41, true);
        source.export_creature_bundle(digest, &bundle).unwrap();
        let mut imp = LineageLibrary::open(LineageLibraryConfig::profile_default(&imp_root)).unwrap();
        let receipt = imp.import_bundle(&bundle).unwrap();
        assert_eq!(
            (receipt.kind, &receipt.manifest_digests, imp.manifest_count().unwrap()),
            (FounderBundleKind::Creature, &vec![digest], 2)
        );
        let genetic = imp
            .resolve_founder_cohort(
                "new-genetic-world",
                500,
                &[FounderSelection { source_manifest_digest: digest, mode: FounderMode::default() }],
            )
            .unwrap();
        assert!(genetic.founders[0].learned_checkpoint_bytes.is_none());
        assert!(matches!(genetic.founders[0].selection.mode, FounderMode::GeneticFounder));
        let offspring = imp
            .resolve_founder_cohort(
                "new-offspring-world",
                502,
                &[FounderSelection {
                    source_manifest_digest: digest,
                    mode: FounderMode::GeneticOffspring { mutation_seed: 77 },
                }],
            )
            .unwrap_err();
        assert!(offspring.to_string().contains("composite reproduction"));
        assert!(imp
            .resolve_founder_cohort(
                "new-learned-world",
                501,
                &[FounderSelection {
                    source_manifest_digest: digest,
                    mode: FounderMode::MindStateClone { checkpoint_digest: cp_digest.unwrap() }
                }]
            )
            .is_err());
        drop((imp, source));
        let _ = (
            alife_storage::remove_dir_all(src_root),
            alife_storage::remove_dir_all(imp_root),
            alife_storage::remove_file(bundle),
        );
    }

    #[test]
    fn cohort_bundle_preserves_distinct_selected_creatures() {
        let (src_root, imp_root, bundle) = (
            temp_root("cohort-source"),
            temp_root("cohort-import"),
            temp_root("cohort-bundle").with_extension("alife-cohort"),
        );
        let (mut source, first, _) = archive_fixture(&src_root, 51, false);
        let second = archive_birth_for(&mut source, "founder-source-two", 52);
        source.export_cohort_bundle(&[first, second], &bundle).unwrap();
        let mut imp = LineageLibrary::open(LineageLibraryConfig::profile_default(&imp_root)).unwrap();
        let receipt = imp.import_bundle(&bundle).unwrap();
        assert_eq!(
            (receipt.kind, receipt.manifest_digests.len(), imp.manifest_count().unwrap()),
            (FounderBundleKind::Cohort, 2, 2)
        );
        let sels: Vec<_> = receipt
            .manifest_digests
            .iter()
            .map(|&d| FounderSelection { source_manifest_digest: d, mode: FounderMode::GeneticFounder })
            .collect();
        let cohort = imp.resolve_founder_cohort("new-cohort-world", 800, &sels).unwrap();
        assert_eq!(cohort.founders.len(), 2);
        assert_ne!(
            cohort.founders[0].provenance.remap.target_organism_id,
            cohort.founders[1].provenance.remap.target_organism_id
        );
        drop((imp, source));
        let _ = (
            alife_storage::remove_dir_all(src_root),
            alife_storage::remove_dir_all(imp_root),
            alife_storage::remove_file(bundle),
        );
    }

    #[test]
    fn malformed_bundle_cannot_publish_partial_content() {
        let (src_root, imp_root) = (temp_root("missing-source"), temp_root("missing-import"));
        let (bundle, bad) = (
            temp_root("missing-bundle").with_extension("alife-creature"),
            temp_root("missing-bad").with_extension("alife-creature"),
        );
        let (source, digest, _) = archive_fixture(&src_root, 61, false);
        source.export_creature_bundle(digest, &bundle).unwrap();
        let encoded = zstd::stream::decode_all(fs::read(&bundle).unwrap().as_slice()).unwrap();
        let (kind, mut entries) = decode_bundle(&encoded).unwrap();
        entries.retain(|e| !e.path.starts_with("assets/"));
        alife_storage::write(
            &bad,
            zstd::stream::encode_all(encode_bundle(kind, &entries).unwrap().as_slice(), 3).unwrap(),
        )
        .unwrap();
        let mut imp = LineageLibrary::open(LineageLibraryConfig::profile_default(&imp_root)).unwrap();
        assert!(imp.import_bundle(&bad).is_err());
        assert_eq!(imp.manifest_count().unwrap(), 0);
        assert!(fs::read_dir(imp_root.join("assets")).unwrap().next().is_none());
        assert!(fs::read_dir(imp_root.join("manifests")).unwrap().next().is_none());
        drop((imp, source));
        let _ = (
            alife_storage::remove_dir_all(src_root),
            alife_storage::remove_dir_all(imp_root),
            alife_storage::remove_file(bundle),
            alife_storage::remove_file(bad),
        );
    }

    #[test]
    fn unsafe_duplicate_oversized_and_digest_mismatch_entries_are_rejected() {
        let bytes = b"safe".to_vec();
        let digest = digest_bytes(&bytes);
        assert!(encode_bundle(
            FounderBundleKind::Creature,
            &[BundleEntry { path: "../escape".into(), digest, bytes: bytes.clone() }]
        )
        .is_err());
        assert!(encode_bundle(
            FounderBundleKind::Creature,
            &[
                BundleEntry { path: "assets/same".into(), digest, bytes: bytes.clone() },
                BundleEntry { path: "assets/same".into(), digest, bytes: bytes.clone() },
            ]
        )
        .is_err());
        let mut oversized = Vec::new();
        oversized.extend_from_slice(BUNDLE_MAGIC);
        oversized.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        oversized.push(FounderBundleKind::Creature.byte());
        oversized.extend_from_slice(&1_u32.to_le_bytes());
        oversized.extend_from_slice(&1_u16.to_le_bytes());
        oversized.push(b'x');
        oversized.extend_from_slice(&((MAX_ENTRY_BYTES as u64) + 1).to_le_bytes());
        oversized.extend_from_slice(&[0_u8; 32]);
        assert!(decode_bundle(&oversized).is_err());
        let mut encoded =
            encode_bundle(FounderBundleKind::Creature, &[BundleEntry { path: "assets/value".into(), digest, bytes }])
                .unwrap();
        *encoded.last_mut().unwrap() ^= 0xFF;
        assert!(decode_bundle(&encoded).is_err());
    }

    #[test]
    fn genetic_founders_create_a_complete_valid_new_save() {
        let (arch_root, save_root) = (temp_root("new-save-archive"), temp_root("new-save-root"));
        let (lib, digest, _) = archive_fixture(&arch_root, 81, false);
        let cohort = lib
            .resolve_founder_cohort(
                "founder-world",
                4242,
                &[FounderSelection { source_manifest_digest: digest, mode: FounderMode::GeneticFounder }],
            )
            .unwrap();
        let world = alife_world::HeadlessWorld::new(4242);
        let base = PortableSaveFile::from_headless_world(
            "founder-world",
            &world,
            alife_world::RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        let save = lib.create_new_save_from_founders(base, &save_root, &cohort).unwrap();
        save.validate_with_asset_root(&save_root).unwrap();
        assert_eq!(save.creatures.len(), 1);
        assert_eq!(save.creatures[0].organism_id, cohort.manifest.founders[0].remap.target_organism_id);
        assert_eq!(save.creatures[0].genome_id, cohort.manifest.founders[0].remap.target_genome_id);
        assert!(save.creatures[0].gpu_brain.is_none());
        assert_eq!(save.restore_headless_world().unwrap().organism_entity_ids().len(), 1);
        drop(lib);
        let _ = (alife_storage::remove_dir_all(arch_root), alife_storage::remove_dir_all(save_root));
    }
}
