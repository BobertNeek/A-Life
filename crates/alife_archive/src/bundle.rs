use std::{collections::BTreeSet, fs, path::Path};

use alife_core::{
    ArchiveCheckpointDisposition, BrainCapacityClass, BrainGenome, CreatureArchiveManifest, FoundationWeightAsset,
    FounderCohortManifest, FounderIdentityRemap, FounderMode, FounderProvenance, FounderSelection, GenomeId, LineageId,
    OrganismId, Validate, FOUNDER_COHORT_SCHEMA_VERSION,
};
use alife_world::persistence::{AssetManifestEntry, GpuBrainSaveState, PortableAssetDigest};
use serde::Deserialize;

use super::{digest_bytes, integrity, ArchiveError, LineageLibrary};

pub const MAX_COHORT_FOUNDERS: usize = 256;

#[derive(Debug, Deserialize)]
struct ArchivedGpuCheckpointEnvelope {
    save_state: GpuBrainSaveState,
    manifest_entries: Vec<AssetManifestEntry>,
    checkpoint_digest: [u64; 4],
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

fn validate_entry_path(path: &str) -> Result<(), ArchiveError> {
    alife_core::bail_if!(
        path.is_empty()
            || path.contains(['\\', ':'])
            || !Path::new(path).components().all(|c| matches!(c, std::path::Component::Normal(_))),
        integrity("invalid archive relative path")
    );
    Ok(())
}

fn read_verified_gpu_asset(root: &Path, entry: &AssetManifestEntry) -> Result<Vec<u8>, ArchiveError> {
    validate_entry_path(&entry.relative_path)?;
    let bytes = fs::read(root.join(&entry.relative_path))?;
    alife_core::bail_if!(
        entry.size_bytes.is_some_and(|s| s != bytes.len() as u64)
            || PortableAssetDigest::for_bytes(&bytes) != entry.digest,
        integrity("GPU checkpoint asset digest mismatch")
    );
    Ok(bytes)
}

fn deterministic_remap(
    seed: u64,
    index: u64,
    manifest: &CreatureArchiveManifest,
) -> Result<FounderIdentityRemap, ArchiveError> {
    let mut h = blake3::Hasher::new();
    h.update(b"alife.founder.remap.v1");
    h.update(&seed.to_le_bytes());
    h.update(&index.to_le_bytes());
    h.update(manifest.genetic.source_run_id.as_bytes());
    h.update(&manifest.genetic.organism_id.raw().to_le_bytes());
    let b = h.finalize();
    let u = |off: usize| u64::from_le_bytes(b.as_bytes()[off..off + 8].try_into().expect("8 bytes")).max(1);
    let remap = FounderIdentityRemap {
        source_organism_id: manifest.genetic.organism_id,
        source_genome_id: manifest.genetic.genome_id,
        source_lineage_id: manifest.genetic.lineage_id,
        target_organism_id: OrganismId(u(0)),
        target_genome_id: GenomeId(u(8)),
        target_lineage_id: LineageId(u(16)),
        target_name_id: u(24),
        target_social_id: u(24).wrapping_add(1).max(1),
    };
    remap.validate_contract()?;
    Ok(remap)
}

impl LineageLibrary {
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
            let _ = BrainCapacityClass::production_for_id(manifest.genetic.brain_class_id)?;
            let genome: BrainGenome =
                serde_json::from_slice(&self.read_archive_asset(&manifest.genetic.genome_asset)?)?;
            genome.validate_contract()?;
            if genome.id != manifest.genetic.genome_id || genome.brain_class_id != manifest.genetic.brain_class_id {
                return Err(integrity("genome identity does not match archive manifest"));
            }
            if matches!(selection.mode, FounderMode::GeneticOffspring { .. }) {
                return Err(integrity("archived brain-only offspring are unsupported"));
            }
            let foundation_bytes =
                manifest.genetic.foundation_asset.as_ref().map(|a| self.read_archive_asset(a)).transpose()?;
            if let Some(bytes) = &foundation_bytes {
                alife_core::bail_if!(
                    Some(FoundationWeightAsset::decode_canonical(bytes)?.digest())
                        != manifest.genetic.foundation_payload_digest,
                    integrity("foundation digest does not match archive manifest")
                );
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
                    env.save_state
                        .validate()
                        .map_err(|e| integrity(format!("invalid GPU checkpoint save state: {e}")))?;
                    if env.save_state.organism_id != manifest.genetic.organism_id {
                        return Err(integrity("GPU checkpoint identity does not match archive manifest"));
                    }
                    let mut ids = BTreeSet::new();
                    for e in &env.manifest_entries {
                        if !ids.insert(e.asset_id.as_str()) {
                            return Err(integrity("duplicate GPU checkpoint asset entry"));
                        }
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
}
