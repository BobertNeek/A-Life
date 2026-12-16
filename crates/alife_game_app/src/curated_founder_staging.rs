// The private durable staging graph is called by curated reset dispatch in the
// `bevy-app` production host. Keep it compiled for CPU persistence tests when
// that host is absent, while retaining dead-code checking for desktop builds.
#![cfg_attr(not(feature = "bevy-app"), allow(dead_code))]

use std::{
    fs,
    path::{Path, PathBuf},
};

use alife_archive::{ArchiveError, CompositeGeneticArchiveBatchInput, LineageLibrary, PreparedCompositeBirthBatch};
use alife_core::{
    Blake3Digest, BrainCapacityClass, FoundationGeneticIdentity, FoundationWeightAsset, GenomeId, LineageId,
    OrganismId, ScaffoldContractError, Tick, Validate, WorldEntityId,
};
use alife_runtime::{GpuDurableSaveManifest, GpuLoadedSaveManifest, GpuRuntimeError, GpuSaveManifestCasOutcome};
use alife_world::persistence::{PersistenceError, PortableAssetDigest, PortableSaveFile};
use alife_world::{
    HeadlessWorld, HeadlessWorldSignatureDigest, OrganismRegistryError, WorldObjectKind, WorldOrganismRecord,
};
use thiserror::Error;

use crate::{
    curated_founder_materializer::{CuratedFounderBundle, CuratedFounderBundleEntry},
    CuratedFounderPlan, CuratedFounderResetError, CuratedFounderResetReceipt,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CuratedFounderPublicationStatus {
    Published,
    AlreadyApplied,
    ArchiveCommittedSaveConflict,
    ArchiveCommittedSaveFailure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CuratedFounderSaveState {
    Verified,
    Conflict,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
struct ArchiveReceiptRow {
    final_population_slot: u32,
    world_entity_id: WorldEntityId,
    organism_id: OrganismId,
    genome_id: GenomeId,
    lineage_id: LineageId,
    birth_tick: Tick,
    manifest_digest: Blake3Digest,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CuratedFounderDurablePublicationReceipt {
    reset_receipt: CuratedFounderResetReceipt,
    durable_save_path: PathBuf,
    expected_save_digest: String,
    proposed_save_digest: String,
    final_save_digest: Option<String>,
    archive_source_run: String,
    archive_receipts: Vec<ArchiveReceiptRow>,
    candidate_world_signature: HeadlessWorldSignatureDigest,
    candidate_world_seed: u64,
    candidate_world_tick: Tick,
    status: CuratedFounderPublicationStatus,
}

impl CuratedFounderDurablePublicationReceipt {
    pub(crate) fn archive_receipt_count(&self) -> usize {
        self.archive_receipts.len()
    }
    pub(crate) fn final_save_digest(&self) -> Option<&str> {
        self.final_save_digest.as_deref()
    }
    pub(crate) fn candidate_world_signature(&self) -> HeadlessWorldSignatureDigest {
        self.candidate_world_signature
    }
    pub(crate) fn candidate_world_seed(&self) -> u64 {
        self.candidate_world_seed
    }
    pub(crate) fn candidate_world_tick(&self) -> Tick {
        self.candidate_world_tick
    }
    pub(crate) fn archive_source_run(&self) -> &str {
        &self.archive_source_run
    }
    pub(crate) fn archive_receipt_identities(&self) -> Vec<(u32, WorldEntityId, OrganismId, LineageId, Blake3Digest)> {
        self.archive_receipts
            .iter()
            .map(|r| (r.final_population_slot, r.world_entity_id, r.organism_id, r.lineage_id, r.manifest_digest))
            .collect()
    }
}

#[derive(Debug)]
pub(crate) struct CuratedFounderDurableOperation {
    receipt: CuratedFounderResetReceipt,
    archive_run_id: String,
    bundle: CuratedFounderBundle,
    record_candidates: Vec<WorldOrganismRecord>,
    loaded_generation: GpuLoadedSaveManifest,
    canonical_save_path: PathBuf,
    canonical_asset_root: PathBuf,
    linked_record_candidates: Vec<WorldOrganismRecord>,
    candidate_world_signature: HeadlessWorldSignatureDigest,
    replacement_save: PortableSaveFile,
    proposed_save_digest: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CuratedFounderDurableOperationAttempt {
    Published {
        receipt: CuratedFounderDurablePublicationReceipt,
    },
    AlreadyApplied {
        receipt: CuratedFounderDurablePublicationReceipt,
    },
    ArchiveCommittedSaveConflict {
        receipt: CuratedFounderDurablePublicationReceipt,
        expected_save_digest: String,
        actual_save_digest: String,
        proposed_save_digest: String,
    },
    ArchiveCommittedSaveFailure {
        receipt: CuratedFounderDurablePublicationReceipt,
        cause: String,
        proposed_save_digest: String,
        save_state: CuratedFounderSaveState,
    },
}

#[derive(Debug, Error)]
pub(crate) enum CuratedFounderStagingError {
    #[error("curated founder plan validation failed: {0}")]
    Plan(#[from] CuratedFounderResetError),
    #[error("curated founder bundle mismatch at slot {slot:?}: {field}")]
    BundleMismatch { slot: Option<u32>, field: &'static str },
    #[error("curated founder {field} validation failed: {source}")]
    Contract {
        field: &'static str,
        #[source]
        source: ScaffoldContractError,
    },
    #[error("curated founder world validation failed: {0}")]
    World(#[from] ScaffoldContractError),
    #[error("curated founder record validation failed at slot {slot}: {source}")]
    Record {
        slot: u32,
        #[source]
        source: OrganismRegistryError,
    },
    #[error("curated founder save preflight failed: {0}")]
    Save(#[from] PersistenceError),
    #[error("curated founder durable save preflight failed: {0}")]
    DurableSave(#[from] GpuRuntimeError),
    #[error("curated founder archive preflight failed: {0}")]
    Archive(#[from] ArchiveError),
    #[error("curated founder staging mismatch: {field}")]
    Mismatch { field: &'static str },
    #[error("restored organism registry is not empty: {records} record(s)")]
    ExistingRegistry { records: usize },
    #[error("archive run ID is not portable: {value}")]
    InvalidArchiveRunId { value: String },
    #[error("an archive manifest already exists for organism {organism_id:?}")]
    ArchiveConflict { organism_id: OrganismId },
}

fn check(ok: bool, field: &'static str) -> Result<(), CuratedFounderStagingError> {
    if ok {
        Ok(())
    } else {
        Err(CuratedFounderStagingError::Mismatch { field })
    }
}
fn check_bundle(ok: bool, slot: Option<u32>, field: &'static str) -> Result<(), CuratedFounderStagingError> {
    if ok {
        Ok(())
    } else {
        Err(CuratedFounderStagingError::BundleMismatch { slot, field })
    }
}
fn contract<T>(res: Result<T, ScaffoldContractError>, field: &'static str) -> Result<T, CuratedFounderStagingError> {
    res.map_err(|source| CuratedFounderStagingError::Contract { field, source })
}

impl CuratedFounderDurableOperation {
    pub(crate) fn bind_and_stage(
        plan: &CuratedFounderPlan,
        bundle: CuratedFounderBundle,
        durable_manifest: &GpuDurableSaveManifest,
        canonical_live_world: &HeadlessWorld,
        lineage_library: &LineageLibrary,
        archive_run_id: &str,
    ) -> Result<Self, CuratedFounderStagingError> {
        let loaded_generation = durable_manifest.load()?;
        let canonical_save_path = durable_manifest.save_path().to_path_buf();
        let canonical_asset_root = durable_manifest.asset_root().to_path_buf();
        let source_save = &loaded_generation.save;

        plan.validate()?;
        check_bundle(bundle.identity.plan_receipt == plan.receipt, None, "plan receipt")?;
        check_bundle(bundle.entries.len() == plan.entries.len(), None, "entry count")?;
        validate_archive_run_id(archive_run_id)?;
        source_save.validate_with_asset_root(&canonical_asset_root)?;
        check(
            source_save.save_id == plan.source_save_identity
                && source_save.deterministic_seed == plan.source_save_seed
                && source_save.world.seed == plan.world_seed
                && source_save.world.tick == plan.restored_tick
                && canonical_live_world.seed() == source_save.world.seed
                && canonical_live_world.tick() == source_save.world.tick
                && source_save.gpu_runtime.as_ref().is_none_or(|g| {
                    g.last_safe_checkpoint.save_id == source_save.save_id
                        && g.last_safe_checkpoint.world_tick == plan.restored_tick
                }),
            "source save or restored world identity",
        )?;
        canonical_live_world.validate_organism_bindings()?;
        if !canonical_live_world.organism_registry().is_empty() {
            return Err(CuratedFounderStagingError::ExistingRegistry {
                records: canonical_live_world.organism_registry().len(),
            });
        }
        let mut record_candidates = Vec::with_capacity(bundle.entries.len());
        for (idx, (entry, plan_entry)) in bundle.entries.iter().zip(&plan.entries).enumerate() {
            let slot = idx as u32;
            check_bundle(entry.plan_entry == *plan_entry, Some(slot), "plan entry")?;
            validate_world_agent_binding(canonical_live_world, plan_entry.world_entity_id, plan_entry.organism_id)?;
            if lineage_library.latest_manifest_for(archive_run_id, plan_entry.organism_id)?.is_some() {
                return Err(CuratedFounderStagingError::ArchiveConflict { organism_id: plan_entry.organism_id });
            }
            validate_bundle_entry(plan, entry, plan_entry, slot)?;
            let record = WorldOrganismRecord::newborn(
                plan_entry.organism_id,
                plan_entry.world_entity_id,
                entry.genome.clone(),
                entry.phenotype.clone(),
                plan.restored_tick,
            )
            .map_err(|source| CuratedFounderStagingError::Record { slot, source })?;
            check_bundle(record.biochemistry() == &entry.biochemistry, Some(slot), "newborn biochemistry")?;
            check_bundle(
                record.birth_tick() == plan.restored_tick
                    && record.lifecycle().is_alive()
                    && record.archive().birth_manifest_digest().is_none()
                    && record.archive().life_manifest_digest().is_none(),
                Some(slot),
                "unlinked record candidate",
            )?;
            contract(record.validate_contract(), "record candidate")?;
            record_candidates.push(record);
        }

        let (_, linked_record_candidates, candidate_world, candidate_world_signature) = prepare_batch(
            &plan.receipt,
            archive_run_id,
            &bundle,
            &record_candidates,
            lineage_library,
            canonical_live_world,
            false,
        )?;
        let mut replacement_save = source_save.clone();
        replacement_save.replace_headless_world_snapshot(&candidate_world)?;
        replacement_save.validate_with_asset_root(&canonical_asset_root)?;
        let proposed_save_digest = portable_save_digest(&replacement_save)?;
        Ok(Self {
            receipt: plan.receipt.clone(),
            archive_run_id: archive_run_id.to_string(),
            bundle,
            record_candidates,
            loaded_generation,
            canonical_save_path,
            canonical_asset_root,
            linked_record_candidates,
            candidate_world_signature,
            replacement_save,
            proposed_save_digest,
        })
    }

    pub(crate) fn attempt(
        &self,
        durable_manifest: &GpuDurableSaveManifest,
        lineage_library: &LineageLibrary,
        live_world: &mut HeadlessWorld,
    ) -> Result<CuratedFounderDurableOperationAttempt, CuratedFounderStagingError> {
        use CuratedFounderDurableOperationAttempt as Attempt;
        use CuratedFounderPublicationStatus as Status;

        check(
            self.canonical_save_path.as_path() == durable_manifest.save_path()
                && self.canonical_asset_root.as_path() == durable_manifest.asset_root(),
            "bound source durable manifest provenance",
        )?;
        let asset_root = fs::canonicalize(&self.canonical_asset_root)
            .map_err(|e| CuratedFounderStagingError::DurableSave(GpuRuntimeError::Io(e)))?;
        check(
            durable_manifest.asset_root() == asset_root && durable_manifest.save_path().is_absolute(),
            "durable save or canonical asset-root identity",
        )?;
        let source_save = &self.loaded_generation.save;
        source_save.validate_with_asset_root(&asset_root)?;
        check(
            live_world.seed() == self.receipt.world_seed && live_world.tick() == self.receipt.restored_tick,
            "apply world seed or tick",
        )?;
        live_world.validate_organism_bindings()?;
        for entry in &self.bundle.entries {
            validate_world_agent_binding(live_world, entry.plan_entry.world_entity_id, entry.plan_entry.organism_id)?;
        }

        let (prepared_batch, linked_records, candidate_world, candidate_sig) = prepare_batch(
            &self.receipt,
            &self.archive_run_id,
            &self.bundle,
            &self.record_candidates,
            lineage_library,
            live_world,
            true,
        )?;
        check(
            candidate_sig == self.candidate_world_signature && linked_records == self.linked_record_candidates,
            "retained curated founder candidate",
        )?;
        self.replacement_save.validate_with_asset_root(&asset_root)?;
        let proposed = portable_save_digest(&self.replacement_save)?;
        check(proposed == self.proposed_save_digest, "retained curated founder replacement identity")?;

        let mut receipt = CuratedFounderDurablePublicationReceipt {
            reset_receipt: self.receipt.clone(),
            durable_save_path: durable_manifest.save_path().to_path_buf(),
            expected_save_digest: self.loaded_generation.digest.as_str().to_string(),
            proposed_save_digest: proposed.clone(),
            final_save_digest: None,
            archive_source_run: self.archive_run_id.clone(),
            archive_receipts: Vec::new(),
            candidate_world_signature: self.candidate_world_signature,
            candidate_world_seed: candidate_world.seed(),
            candidate_world_tick: candidate_world.tick(),
            status: Status::ArchiveCommittedSaveFailure,
        };
        let committed = lineage_library.commit_composite_birth_batch(prepared_batch)?;

        let fail = |mut r: CuratedFounderDurablePublicationReceipt, cause: String| {
            r.status = Status::ArchiveCommittedSaveFailure;
            Ok(Attempt::ArchiveCommittedSaveFailure {
                receipt: r,
                cause,
                proposed_save_digest: proposed.clone(),
                save_state: CuratedFounderSaveState::Unknown,
            })
        };
        let conflict = |mut r: CuratedFounderDurablePublicationReceipt, expected: String, actual: String| {
            r.status = Status::ArchiveCommittedSaveConflict;
            Ok(Attempt::ArchiveCommittedSaveConflict {
                receipt: r,
                expected_save_digest: expected,
                actual_save_digest: actual,
                proposed_save_digest: proposed.clone(),
            })
        };

        receipt.archive_receipts = match build_and_verify_archive_rows(
            &self.receipt,
            &self.archive_run_id,
            &self.bundle,
            lineage_library,
            &committed,
        ) {
            Ok(rows) => rows,
            Err(e) => return fail(receipt, e.to_string()),
        };

        let cas = match durable_manifest.compare_and_swap(&self.loaded_generation.digest, &self.replacement_save) {
            Ok(outcome) => outcome,
            Err(GpuRuntimeError::GpuCheckpointManifestConflict { expected, actual }) => {
                match retry_cas_for_equivalent_source_generation(
                    durable_manifest,
                    &self.loaded_generation,
                    &self.replacement_save,
                ) {
                    Ok(Some(outcome)) => outcome,
                    Ok(None) => return conflict(receipt, expected, actual),
                    Err(GpuRuntimeError::GpuCheckpointManifestConflict { expected, actual }) => {
                        return conflict(receipt, expected, actual);
                    }
                    Err(e) => return fail(receipt, e.to_string()),
                }
            }
            Err(e) => return fail(receipt, e.to_string()),
        };

        let (status, final_digest) = match cas {
            GpuSaveManifestCasOutcome::Replaced { replacement_digest } => {
                (Status::Published, replacement_digest.as_str().to_string())
            }
            GpuSaveManifestCasOutcome::AlreadyApplied { replacement_digest } => {
                (Status::AlreadyApplied, replacement_digest.as_str().to_string())
            }
        };
        if final_digest != proposed {
            return fail(receipt, CuratedFounderStagingError::Mismatch { field: "CAS replacement digest" }.to_string());
        }
        receipt.status = status;
        receipt.final_save_digest = Some(final_digest.clone());
        if let Err(e) = verify_durable_reload(
            durable_manifest,
            &asset_root,
            &self.replacement_save,
            &final_digest,
            self.candidate_world_signature,
            candidate_world.seed(),
            candidate_world.tick(),
            &self.linked_record_candidates,
            &receipt.archive_receipts,
        ) {
            return fail(receipt, e.to_string());
        }
        *live_world = candidate_world;
        Ok(match status {
            Status::Published => Attempt::Published { receipt },
            _ => Attempt::AlreadyApplied { receipt },
        })
    }

    #[cfg(test)]
    pub(crate) fn proposed_save_digest(&self) -> &str {
        &self.proposed_save_digest
    }
    pub(crate) fn accepted_bundle(&self) -> &CuratedFounderBundle {
        &self.bundle
    }
}

impl CuratedFounderDurableOperationAttempt {
    pub(crate) const fn status(&self) -> CuratedFounderPublicationStatus {
        use CuratedFounderPublicationStatus as S;
        match self {
            Self::Published { .. } => S::Published,
            Self::AlreadyApplied { .. } => S::AlreadyApplied,
            Self::ArchiveCommittedSaveConflict { .. } => S::ArchiveCommittedSaveConflict,
            Self::ArchiveCommittedSaveFailure { .. } => S::ArchiveCommittedSaveFailure,
        }
    }
    pub(crate) const fn save_state(&self) -> CuratedFounderSaveState {
        match self {
            Self::Published { .. } | Self::AlreadyApplied { .. } => CuratedFounderSaveState::Verified,
            Self::ArchiveCommittedSaveConflict { .. } => CuratedFounderSaveState::Conflict,
            Self::ArchiveCommittedSaveFailure { save_state, .. } => *save_state,
        }
    }
    pub(crate) const fn retains_operation(&self) -> bool {
        matches!(self, Self::ArchiveCommittedSaveConflict { .. } | Self::ArchiveCommittedSaveFailure { .. })
    }
    pub(crate) fn receipt(&self) -> &CuratedFounderDurablePublicationReceipt {
        match self {
            Self::Published { receipt }
            | Self::AlreadyApplied { receipt }
            | Self::ArchiveCommittedSaveConflict { receipt, .. }
            | Self::ArchiveCommittedSaveFailure { receipt, .. } => receipt,
        }
    }
    pub(crate) fn expected_save_digest(&self) -> Option<&str> {
        match self {
            Self::ArchiveCommittedSaveConflict { expected_save_digest, .. } => Some(expected_save_digest),
            _ => None,
        }
    }
    pub(crate) fn actual_save_digest(&self) -> Option<&str> {
        match self {
            Self::ArchiveCommittedSaveConflict { actual_save_digest, .. } => Some(actual_save_digest),
            _ => None,
        }
    }
    pub(crate) fn proposed_save_digest(&self) -> &str {
        match self {
            Self::Published { receipt } | Self::AlreadyApplied { receipt } => &receipt.proposed_save_digest,
            Self::ArchiveCommittedSaveConflict { proposed_save_digest, .. }
            | Self::ArchiveCommittedSaveFailure { proposed_save_digest, .. } => proposed_save_digest,
        }
    }
    pub(crate) fn cause(&self) -> Option<&str> {
        match self {
            Self::ArchiveCommittedSaveFailure { cause, .. } => Some(cause),
            _ => None,
        }
    }
    pub(crate) fn final_save_digest(&self) -> Option<&str> {
        self.receipt().final_save_digest.as_deref()
    }
}

fn validate_world_agent_binding(
    world: &HeadlessWorld,
    entity_id: WorldEntityId,
    organism_id: OrganismId,
) -> Result<(), CuratedFounderStagingError> {
    let obj = world.entity(entity_id).ok_or(CuratedFounderStagingError::Mismatch { field: "target world entity" })?;
    check(obj.kind == WorldObjectKind::Agent && obj.organism_id == Some(organism_id), "target world binding")
}

fn prepare_batch(
    receipt: &CuratedFounderResetReceipt,
    archive_run_id: &str,
    bundle: &CuratedFounderBundle,
    record_candidates: &[WorldOrganismRecord],
    lineage_library: &LineageLibrary,
    world: &HeadlessWorld,
    allow_existing_registry: bool,
) -> Result<
    (PreparedCompositeBirthBatch, Vec<WorldOrganismRecord>, HeadlessWorld, HeadlessWorldSignatureDigest),
    CuratedFounderStagingError,
> {
    if !allow_existing_registry && !world.organism_registry().is_empty() {
        return Err(CuratedFounderStagingError::ExistingRegistry { records: world.organism_registry().len() });
    }
    let asset = contract(
        FoundationWeightAsset::builtin_nano512_v1(receipt.sensor_profile),
        "checked Nano512 foundation asset",
    )?;
    let fm = asset.manifest();
    let expected = contract(
        FoundationGeneticIdentity::new(
            fm.foundation_id().raw(),
            fm.foundation_version().raw() as u16,
            fm.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        ),
        "checked Nano512 foundation identity",
    )?;
    check(
        receipt.foundation == expected && receipt.foundation_content_digest == asset.digest(),
        "checked Nano512 foundation identity or digest",
    )?;
    let foundation_bytes = contract(asset.encode_canonical(), "canonical Nano512 foundation bytes")?;
    let inputs: Vec<_> = bundle
        .entries
        .iter()
        .map(|entry| CompositeGeneticArchiveBatchInput {
            source_run_id: archive_run_id,
            organism_id: entry.plan_entry.organism_id,
            genome_id: entry.plan_entry.genome_id,
            lineage_id: entry.plan_entry.lineage_id,
            birth_tick: receipt.restored_tick,
            foundation: receipt.foundation,
            foundation_content_digest: receipt.foundation_content_digest,
            sensor_profile: receipt.sensor_profile,
            projection_receipt: Some(entry.projection.receipt()),
            phenotype_hash: entry.projection.receipt().phenotype_hash(),
            creature_genome: &entry.genome,
            phenotype: entry.projection.compiled_phenotype(),
            foundation_asset_bytes: &foundation_bytes,
        })
        .collect();
    let prepared = lineage_library.prepare_composite_birth_batch(&inputs)?;
    let mut linked = record_candidates.to_vec();
    for (slot, (record, digest)) in linked.iter_mut().zip(prepared.manifest_digests()).enumerate() {
        record
            .link_birth_manifest(digest)
            .map_err(|source| CuratedFounderStagingError::Record { slot: slot as u32, source })?;
    }
    if !world.organism_registry().is_empty() && !registry_matches_records(world, &linked) {
        return Err(CuratedFounderStagingError::Mismatch { field: "already-applied candidate registry" });
    }
    let mut candidate_world = world.clone();
    candidate_world.replace_organism_registry_exact(linked.clone())?;
    let sig = candidate_world.canonical_signature_digest()?;
    Ok((prepared, linked, candidate_world, sig))
}

fn retry_cas_for_equivalent_source_generation(
    durable_manifest: &GpuDurableSaveManifest,
    bound_source: &GpuLoadedSaveManifest,
    replacement_save: &PortableSaveFile,
) -> Result<Option<GpuSaveManifestCasOutcome>, GpuRuntimeError> {
    let current = durable_manifest.load()?;
    if current.save != bound_source.save
        || durable_manifest.load_sleep_transaction_journal(&current)?
            != durable_manifest.load_sleep_transaction_journal(bound_source)?
    {
        return Ok(None);
    }
    durable_manifest.compare_and_swap(&current.digest, replacement_save).map(Some)
}

fn portable_save_digest(save: &PortableSaveFile) -> Result<String, CuratedFounderStagingError> {
    let json = serde_json::to_vec_pretty(save).map_err(PersistenceError::Json)?;
    Ok(PortableAssetDigest::for_bytes(&json).0)
}

fn registry_matches_records(world: &HeadlessWorld, expected: &[WorldOrganismRecord]) -> bool {
    let mut actual: Vec<_> = world.organism_registry().iter().collect();
    let mut expected: Vec<_> = expected.iter().collect();
    actual.sort_by_key(|r| r.organism_id().raw());
    expected.sort_by_key(|r| r.organism_id().raw());
    actual == expected
}

fn build_and_verify_archive_rows(
    receipt: &CuratedFounderResetReceipt,
    archive_run_id: &str,
    bundle: &CuratedFounderBundle,
    lineage_library: &LineageLibrary,
    committed: &alife_archive::CommittedCompositeBirthBatch,
) -> Result<Vec<ArchiveReceiptRow>, CuratedFounderStagingError> {
    check(committed.len() == bundle.entries.len(), "committed archive receipt count")?;
    let mut rows = Vec::with_capacity(committed.len());
    for (idx, committed_entry) in committed.entries().iter().enumerate() {
        let entry = &bundle.entries[idx];
        let pe = entry.plan_entry;
        check(
            committed_entry.organism_id() == pe.organism_id
                && committed_entry.genome_id() == pe.genome_id
                && committed_entry.lineage_id() == pe.lineage_id
                && committed_entry.birth_tick() == receipt.restored_tick,
            "durable archive receipt identity",
        )?;
        let digest = committed_entry.manifest_digest();
        check(
            lineage_library.latest_manifest_for(archive_run_id, pe.organism_id)? == Some(digest),
            "durable latest archive manifest",
        )?;
        let manifest = lineage_library.load_manifest(digest)?;
        let g = &manifest.genetic;
        let pheno = entry.projection.compiled_phenotype();
        check(
            g.source_run_id == archive_run_id
                && g.organism_id == pe.organism_id
                && g.genome_id == pe.genome_id
                && g.lineage_id == Some(pe.lineage_id)
                && g.birth_tick == receipt.restored_tick
                && g.brain_class_id == receipt.foundation.brain_class_id
                && g.sensor_profile == receipt.sensor_profile
                && g.phenotype_hash == entry.projection.receipt().phenotype_hash()
                && g.foundation_id.map(|v| v.raw()) == Some(receipt.foundation.foundation_id)
                && g.foundation_version.map(|v| v.raw()) == Some(u32::from(receipt.foundation.version))
                && g.compatibility_family_id.map(|v| v.raw()) == Some(receipt.foundation.compatibility_family_id)
                && g.foundation_payload_digest == Some(receipt.foundation_content_digest)
                && g.genome_asset.size_bytes != 0
                && g.composite_genome_asset.is_some()
                && g.foundation_asset.is_some()
                && g.persistent_address_map_digest == pheno.persistent_address_map().digest()
                && g.language_codebook_id == pheno.language_codebook().id()
                && g.language_codebook_digest == pheno.language_codebook().canonical_digest()
                && manifest.previous_manifest_digest.is_none()
                && manifest.life.is_none(),
            "durable archive manifest identity",
        )?;
        rows.push(ArchiveReceiptRow {
            final_population_slot: pe.final_population_slot,
            world_entity_id: pe.world_entity_id,
            organism_id: pe.organism_id,
            genome_id: pe.genome_id,
            lineage_id: pe.lineage_id,
            birth_tick: receipt.restored_tick,
            manifest_digest: digest,
        });
    }
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn verify_durable_reload(
    durable_manifest: &GpuDurableSaveManifest,
    canonical_asset_root: &Path,
    replacement_save: &PortableSaveFile,
    final_save_digest: &str,
    candidate_world_signature: HeadlessWorldSignatureDigest,
    candidate_world_seed: u64,
    candidate_world_tick: Tick,
    linked_record_candidates: &[WorldOrganismRecord],
    archive_receipts: &[ArchiveReceiptRow],
) -> Result<(), CuratedFounderStagingError> {
    let loaded = durable_manifest.load()?;
    check(
        loaded.save == *replacement_save && loaded.digest.as_str() == final_save_digest,
        "durable replacement save reload",
    )?;
    loaded.save.validate_with_asset_root(canonical_asset_root)?;
    let restored = loaded.save.restore_headless_world()?;
    check(
        restored.seed() == candidate_world_seed
            && restored.tick() == candidate_world_tick
            && restored.canonical_signature_digest()? == candidate_world_signature
            && registry_matches_records(&restored, linked_record_candidates),
        "durable restored candidate world",
    )?;
    for row in archive_receipts {
        let rec = restored
            .organism_registry()
            .get(row.organism_id)
            .ok_or(CuratedFounderStagingError::Mismatch { field: "durable restored registry link" })?;
        check(
            rec.world_entity_id() == row.world_entity_id
                && rec.archive().birth_manifest_digest() == Some(row.manifest_digest),
            "durable restored archive link",
        )?;
    }
    Ok(())
}

fn validate_archive_run_id(archive_run_id: &str) -> Result<(), CuratedFounderStagingError> {
    if archive_run_id.trim().is_empty()
        || archive_run_id.chars().count() > 96
        || !archive_run_id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(CuratedFounderStagingError::InvalidArchiveRunId { value: archive_run_id.to_string() });
    }
    Ok(())
}

fn validate_bundle_entry(
    plan: &CuratedFounderPlan,
    entry: &CuratedFounderBundleEntry,
    pe: &crate::CuratedFounderPlanEntry,
    slot: u32,
) -> Result<(), CuratedFounderStagingError> {
    let slot = Some(slot);
    check_bundle(entry.genome.foundation == plan.foundation, slot, "genome foundation")?;
    contract(entry.genome.validate_contract(), "bundle genome")?;
    check_bundle(
        entry.genome.id == pe.genome_id
            && entry.genome.lineage_id == pe.lineage_id
            && entry.genome.conception_seed == pe.conception_seed,
        slot,
        "genome identity",
    )?;
    let expected_phenotype = contract(entry.genome.express(), "bundle genome expression")?;
    check_bundle(
        entry.phenotype == expected_phenotype
            && entry.phenotype.source_genome_id == pe.genome_id
            && entry.phenotype.lineage_id == pe.lineage_id,
        slot,
        "phenotype identity",
    )?;
    contract(entry.biochemistry.validate_contract(), "bundle biochemistry")?;
    check_bundle(
        entry.biochemistry.source_genome_id == pe.genome_id
            && entry.biochemistry.tick == plan.restored_tick
            && entry.biochemistry.homeostasis.tick == plan.restored_tick,
        slot,
        "per-entry biochemistry identity or tick",
    )?;
    contract(entry.biochemistry.validate_against(&entry.phenotype), "bundle biochemistry")?;
    contract(entry.projection.validate(), "bundle projection")?;
    contract(entry.projection.receipt().validate_against_projection(&entry.projection), "bundle projection receipt")?;
    check_bundle(
        entry.projection.source_genome_id() == pe.genome_id
            && entry.projection.lineage_id() == pe.lineage_id
            && entry.projection.foundation() == &plan.foundation
            && entry.projection.sensor_profile() == plan.sensor_profile
            && entry.projection.foundation_asset_digest() == plan.foundation_content_digest
            && entry.projection.source_brain_genome() == &entry.phenotype.brain_genome
            && entry.projection.genetic_provenance() == &entry.phenotype.genetic_provenance
            && entry.projection.receipt().source_genome_id() == pe.genome_id
            && entry.projection.receipt().lineage_id() == pe.lineage_id
            && entry.projection.compiled_phenotype().phenotype_hash() == entry.projection.receipt().phenotype_hash(),
        slot,
        "projection identity or phenotype",
    )
}
