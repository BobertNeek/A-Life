use super::candidate_index::target_bins;
use super::*;
use crate::predictive::GroundedSuccessorPredictor;
use crate::sleep::{SleepConsolidator, SleepReplayEvidence, SleepWorkReceipt};
use crate::{
    ContractError::{InvalidMemoryQuery, MemoryCompactionConflict},
    ContractResult, HomeostaticSnapshot, Tick, TopologySidecar,
};

pub const PORTABLE_MEMORY_BANK_ASSET_SCHEMA_VERSION: u16 = 2;

const PORTABLE_MEMORY_RECORD_DOMAIN: &[u8] = b"ALIFE-PORTABLE-MEMORY-RECORD-V2";
const PORTABLE_MEMORY_BANK_DOMAIN: &[u8] = b"ALIFE-PORTABLE-MEMORY-BANK-V2";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableMemoryRecordV2 {
    pub schema_version: u16,
    pub memory_id_raw: u64,
    pub organism_id_raw: u64,
    pub sealed_sequence_id_raw: u64,
    pub first_tick_raw: u64,
    pub last_tick_raw: u64,
    pub profile_id_raw: u16,
    pub profile_schema_version: u16,
    pub sensory_abi_version_raw: u16,
    pub query_version_raw: u16,
    pub action_id_raw: u32,
    pub action_kind_raw: u8,
    pub family_raw: u16,
    pub tracked_object_id_raw: u64,
    pub target_bins: [i8; CANDIDATE_FEATURE_COUNT],
    pub query_feature_bits: Vec<u32>,
    pub target_latent_bits: Vec<u32>,
    pub family_value_bits: Vec<u32>,
    pub confidence_bits: u32,
    pub salience_q16: u16,
    pub observation_count: u32,
    pub canonical_digest: [u64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome_contact: Option<PhysicalContactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executed_actions_json: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableMemoryBankAssetV2 {
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub profile: crate::SensorProfileIdentity,
    pub capacity: u32,
    pub max_feature_len: u32,
    pub max_match_count: u32,
    pub min_match_score_bits: u32,
    pub empty_confidence_bits: u32,
    pub generation: u64,
    pub next_memory_id_raw: u64,
    pub last_observed_sequence_id_raw: u64,
    pub merge_count: u64,
    pub eviction_count: u64,
    pub records: Vec<PortableMemoryRecordV2>,
    pub active_bank_digest: [u64; 4],
    pub canonical_digest: [u64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryUpdateKind {
    IgnoredLowInformation,
    IgnoredLowerRetention,
    Inserted { inserted: MemoryId },
    Merged { into: MemoryId },
    Evicted { removed: MemoryId, inserted: MemoryId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryUpdateReceipt {
    #[serde(default)]
    pub runtime_approximate: bool,
    pub sealed_sequence_id: ExperienceSequenceId,
    pub organism_id_raw: u64,
    pub bucket: MemoryBucketReceiptKey,
    pub target_bucket: TargetMemoryBucketReceiptKey,
    pub input_generation: u64,
    pub output_generation: u64,
    pub kind: MemoryUpdateKind,
    pub record_count: u32,
    pub capacity: u32,
    pub merge_count: u64,
    pub eviction_count: u64,
    pub before_digest: [u64; 4],
    pub after_digest: [u64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCompactionIdentity {
    pub organism_id_raw: u64,
    pub cycle_id: u64,
    pub policy_version: u16,
    pub max_records_after: u32,
    pub input_generation: u64,
    pub input_digest: [u64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCompactionReceipt {
    pub identity: MemoryCompactionIdentity,
    pub output_generation: u64,
    pub output_digest: [u64; 4],
    pub merged: u32,
    pub evicted: u32,
    pub record_count: u32,
    pub capacity: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryCompactionPhase {
    Idle,
    Pending {
        cycle_id: u64,
        input_generation: u64,
        input_digest: [u64; 4],
        max_records_after: u32,
        policy_version: u16,
    },
    Staged {
        cycle_id: u64,
        input_generation: u64,
        output_generation: u64,
        input_digest: [u64; 4],
        output_digest: [u64; 4],
        receipt: MemoryCompactionReceipt,
    },
    Committed {
        cycle_id: u64,
        output_generation: u64,
        output_digest: [u64; 4],
        receipt: MemoryCompactionReceipt,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCompactionCheckpoint {
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub active_generation: u64,
    pub active_digest: [u64; 4],
    pub last_committed_cycle_id: Option<u64>,
    pub next_cycle_id: u64,
    pub phase: MemoryCompactionPhase,
}

impl MemoryCompactionCheckpoint {
    pub fn validate_contract(&self) -> ContractResult<()> {
        let err = InvalidMemoryQuery;
        bail_if!(
            self.schema_version != MEMORY_RECALL_SCHEMA_VERSION || self.organism_id_raw == 0 || self.next_cycle_id == 0,
            err
        );
        let invalid = match self.phase {
            MemoryCompactionPhase::Idle => false,
            MemoryCompactionPhase::Pending {
                cycle_id,
                input_generation,
                input_digest,
                max_records_after,
                policy_version,
            } => {
                cycle_id == 0
                    || self.next_cycle_id != cycle_id.saturating_add(1)
                    || input_generation != self.active_generation
                    || input_digest != self.active_digest
                    || max_records_after == 0
                    || policy_version == 0
            }
            MemoryCompactionPhase::Staged {
                cycle_id,
                input_generation,
                output_generation,
                input_digest,
                output_digest,
                receipt,
            } => {
                self.next_cycle_id != cycle_id.saturating_add(1)
                    || input_generation != self.active_generation
                    || input_digest != self.active_digest
                    || output_generation != input_generation.saturating_add(1)
                    || receipt.identity.cycle_id != cycle_id
                    || receipt.identity.input_generation != input_generation
                    || receipt.identity.input_digest != input_digest
                    || receipt.output_generation != output_generation
                    || receipt.output_digest != output_digest
            }
            MemoryCompactionPhase::Committed { cycle_id, output_generation, output_digest, receipt } => {
                self.last_committed_cycle_id != Some(cycle_id)
                    || self.next_cycle_id != cycle_id.saturating_add(1)
                    || self.active_generation != output_generation
                    || self.active_digest != output_digest
                    || receipt.identity.cycle_id != cycle_id
                    || receipt.output_generation != output_generation
                    || receipt.output_digest != output_digest
            }
        };
        crate::reject_if(invalid, err)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreparedMemoryCompaction {
    checkpoint: MemoryCompactionCheckpoint,
    receipt: MemoryCompactionReceipt,
}

#[derive(Debug)]
pub struct MemorySidecarObservationUndo {
    bank_undo: super::MemoryBankObservationUndo,
    previous_runtime_checks_deferred: bool,
    previous_compaction: MemoryCompactionCheckpoint,
    previous_staged_bank: Option<MemoryBank>,
}

#[derive(Debug, Clone)]
pub struct MemorySidecarState {
    runtime_checks_deferred: bool,
    canonical_checkpoint: std::sync::OnceLock<MemoryCompactionCheckpoint>,
    organism_id: OrganismId,
    profile: crate::SensorProfileIdentity,
    bank: MemoryBank,
    compaction: MemoryCompactionCheckpoint,
    staged_bank: Option<MemoryBank>,
}

impl PartialEq for MemorySidecarState {
    fn eq(&self, other: &Self) -> bool {
        self.organism_id == other.organism_id
            && self.profile == other.profile
            && self.bank == other.bank
            && self.staged_bank == other.staged_bank
            && self.compaction_checkpoint() == other.compaction_checkpoint()
    }
}

impl MemorySidecarState {
    fn from_parts(
        organism_id: OrganismId,
        profile: crate::SensorProfileIdentity,
        bank: MemoryBank,
        compaction: MemoryCompactionCheckpoint,
        staged_bank: Option<MemoryBank>,
    ) -> Self {
        Self {
            runtime_checks_deferred: false,
            canonical_checkpoint: Default::default(),
            organism_id,
            profile,
            bank,
            compaction,
            staged_bank,
        }
    }
    fn idle_compaction(organism_id: OrganismId, bank: &MemoryBank) -> ContractResult<MemoryCompactionCheckpoint> {
        let compaction = MemoryCompactionCheckpoint {
            schema_version: MEMORY_RECALL_SCHEMA_VERSION,
            organism_id_raw: organism_id.raw(),
            active_generation: bank.candidate_store.generation,
            active_digest: bank.candidate_store.digest(bank.config.capacity)?,
            last_committed_cycle_id: None,
            next_cycle_id: 1,
            phase: MemoryCompactionPhase::Idle,
        };
        compaction.validate_contract()?;
        Ok(compaction)
    }
    fn check_draft_owner(&self, draft: &PerceptionFrameDraft) -> ContractResult<()> {
        crate::reject_if(
            draft.organism_id() != self.organism_id || draft.profile_provenance().identity() != self.profile,
            ContractError::BrainOwnershipMismatch,
        )
    }

    pub fn new(organism_id: OrganismId, config: MemoryBankConfig) -> ContractResult<Self> {
        Self::new_profiled(
            organism_id,
            crate::SensorProfileIdentity {
                profile_id: crate::SensorProfile::PrivilegedAffordanceV1.into(),
                profile_schema_version: 1,
                sensory_abi_version: crate::SensoryAbiVersion::CURRENT.raw(),
            },
            config,
        )
    }
    pub fn new_profiled(
        organism_id: OrganismId,
        profile: crate::SensorProfileIdentity,
        config: MemoryBankConfig,
    ) -> ContractResult<Self> {
        organism_id.validate()?;
        profile.validate_contract()?;
        let bank = MemoryBank::new(config)?;
        let compaction = Self::idle_compaction(organism_id, &bank)?;
        Ok(Self::from_parts(organism_id, profile, bank, compaction, None))
    }
    copy_getters! { organism_id: OrganismId, profile: crate::SensorProfileIdentity }
    ref_getters! { bank: &MemoryBank }

    pub fn run_bounded_sleep_transaction(
        &mut self,
        consolidator: &SleepConsolidator,
        homeostasis: &HomeostaticSnapshot,
        tick: Tick,
        evidence: &SleepReplayEvidence,
        predictor: &mut GroundedSuccessorPredictor,
        topology: &mut TopologySidecar,
    ) -> ContractResult<SleepWorkReceipt> {
        evidence.validate_contract()?;
        bail_if!(
            evidence.prediction_targets.iter().any(|target| target.organism_id != self.organism_id),
            ContractError::BrainOwnershipMismatch
        );
        consolidator.run_bounded_transaction(homeostasis, tick, evidence, &mut self.bank, predictor, topology)
    }
    pub fn compaction_checkpoint(&self) -> &MemoryCompactionCheckpoint {
        if !self.runtime_checks_deferred {
            return &self.compaction;
        }
        self.canonical_checkpoint.get_or_init(|| {
            let mut checkpoint = self.compaction;
            // Only internally generated, owner-checked records reach here.
            // Portable export/restore still validate the complete real bank.
            checkpoint.active_digest = self
                .bank
                .candidate_store
                .digest(self.bank.capacity())
                .expect("runtime memory remains valid at checkpoint boundary");
            checkpoint
        })
    }
    fn materialize_checkpoint(&mut self) {
        if self.runtime_checks_deferred {
            self.compaction = *self.compaction_checkpoint();
            self.runtime_checks_deferred = false;
            self.canonical_checkpoint.take();
        }
    }
    pub fn runtime_generation_binding(&self) -> [u64; 4] {
        self.bank.runtime_generation_binding(self.organism_id)
    }

    /// A breed receives the evolved memory budget, never the previous owner's
    /// episodes, joint events, compaction journal or experience sequence.
    pub fn for_promoted_founder(&self, organism_id: OrganismId) -> ContractResult<Self> {
        Self::new_profiled(organism_id, self.profile, self.bank.config)
    }

    pub fn latest_durable_sequence_raw(&self) -> u64 {
        self.bank.candidate_store.last_sequence_by_organism.get(&self.organism_id.raw()).copied().unwrap_or(0)
    }
    pub fn recall_frame(&self, draft: &PerceptionFrameDraft) -> ContractResult<PreparedMemoryRecall> {
        bail_if!(draft.organism_id() != self.organism_id, InvalidMemoryQuery);
        bail_if!(draft.profile_provenance().identity() != self.profile, ContractError::SensorProfileMismatch);
        self.bank.recall_frame(draft)
    }
    pub fn recall_frame_with_execution_evidence(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> ContractResult<PreparedMemoryRecall> {
        self.check_draft_owner(draft)?;
        self.bank.recall_frame_with_execution_evidence(draft)
    }
    pub fn recall_frame_runtime_with_execution_evidence(
        &self,
        draft: &PerceptionFrameDraft,
        cache: &RuntimeMemoryRecallCache,
        refresh: bool,
    ) -> ContractResult<(PreparedMemoryRecall, Option<RuntimeMemoryRecallCache>)> {
        self.check_draft_owner(draft)?;
        self.bank.recall_frame_runtime_with_execution_evidence(draft, cache, refresh)
    }

    /// Offboard diagnostics only; reported work never changes cognitive debt.
    pub fn inspect_execution_evidence(
        &self,
        recall: &FinalizedMemoryRecall,
    ) -> ContractResult<ExecutionEvidenceInspectionV1> {
        bail_if!(
            recall.receipt.organism_id_raw != self.organism_id.raw() || recall.context.profile != self.profile,
            ContractError::BrainOwnershipMismatch
        );
        self.bank.inspect_execution_evidence(recall)
    }
    pub fn recall_frame_runtime(
        &self,
        draft: &PerceptionFrameDraft,
        cache: &RuntimeMemoryRecallCache,
        refresh: bool,
    ) -> ContractResult<(PreparedMemoryRecall, Option<RuntimeMemoryRecallCache>)> {
        self.check_draft_owner(draft)?;
        self.bank.recall_frame_runtime(draft, cache, refresh)
    }
    pub fn observe_sealed_patch(&mut self, patch: &ExperiencePatch) -> ContractResult<MemoryUpdateReceipt> {
        self.observe_sealed_patch_with_undo(patch, false).map(|(r, _)| r)
    }
    pub fn observe_sealed_patch_runtime(&mut self, patch: &ExperiencePatch) -> ContractResult<MemoryUpdateReceipt> {
        self.observe_sealed_patch_with_undo(patch, true).map(|(r, _)| r)
    }

    /// Observes a sealed patch and returns a lightweight exact undo token so
    /// callers can roll back a staged tick without cloning the entire memory bank.
    pub fn observe_sealed_patch_with_undo(
        &mut self,
        patch: &ExperiencePatch,
        runtime: bool,
    ) -> ContractResult<(MemoryUpdateReceipt, MemorySidecarObservationUndo)> {
        bail_if!(
            matches!(
                self.compaction.phase,
                MemoryCompactionPhase::Pending { .. } | MemoryCompactionPhase::Staged { .. }
            ),
            MemoryCompactionConflict
        );
        bail_if!(patch.pre_action().organism_id != self.organism_id, InvalidMemoryQuery);
        bail_if!(patch.header().sensor_profile.identity() != self.profile, ContractError::SensorProfileMismatch);
        let previous_runtime_checks_deferred = self.runtime_checks_deferred;
        let previous_compaction = self.compaction;
        let (receipt, bank_undo) = self.bank.observe_sealed_patch_with_undo(patch, runtime)?;
        let previous_staged_bank = self.staged_bank.take();
        self.canonical_checkpoint.take();
        self.runtime_checks_deferred = runtime;
        self.compaction.active_generation = receipt.output_generation;
        self.compaction.active_digest = receipt.after_digest;
        self.compaction.phase = MemoryCompactionPhase::Idle;
        let undo = MemorySidecarObservationUndo {
            bank_undo,
            previous_runtime_checks_deferred,
            previous_compaction,
            previous_staged_bank,
        };
        if let Err(error) = self.compaction.validate_contract() {
            self.restore_observation_undo(undo);
            return Err(error);
        }
        Ok((receipt, undo))
    }
    pub fn restore_observation_undo(&mut self, undo: MemorySidecarObservationUndo) {
        self.bank.restore_observation_undo(undo.bank_undo);
        self.canonical_checkpoint.take();
        self.runtime_checks_deferred = undo.previous_runtime_checks_deferred;
        self.compaction = undo.previous_compaction;
        self.staged_bank = undo.previous_staged_bank;
    }
    pub fn prepare_compaction(
        &mut self,
        cycle_id: u64,
        max_records_after: u32,
        policy_version: u16,
    ) -> ContractResult<PreparedMemoryCompaction> {
        self.materialize_checkpoint();
        self.compaction.validate_contract()?;
        bail_if!(
            cycle_id == 0
                || max_records_after == 0
                || policy_version == 0
                || usize::try_from(max_records_after).unwrap_or(usize::MAX) > self.bank.config.capacity,
            InvalidMemoryQuery
        );
        let previous_checkpoint = self.compaction;
        match self.compaction.phase {
            MemoryCompactionPhase::Committed { cycle_id: committed_cycle, receipt, .. } => {
                if cycle_id == committed_cycle
                    && receipt.identity.max_records_after == max_records_after
                    && receipt.identity.policy_version == policy_version
                {
                    return Ok(PreparedMemoryCompaction { checkpoint: self.compaction, receipt });
                }
                bail_if!(cycle_id != self.compaction.next_cycle_id, MemoryCompactionConflict);
                // A second sleep cycle can legitimately begin before another
                // waking patch mutates memory (for example after restoring at
                // a sealed sleep boundary). Preserve the committed identity
                // for rollback while allowing the unchanged active bank to be
                // compacted under the next cycle ID.
                self.compaction.phase = MemoryCompactionPhase::Idle;
                self.staged_bank = None;
            }
            MemoryCompactionPhase::Staged { cycle_id: staged_cycle, receipt, .. } => {
                if cycle_id == staged_cycle
                    && receipt.identity.max_records_after == max_records_after
                    && receipt.identity.policy_version == policy_version
                    && self.staged_bank.is_some()
                {
                    return Ok(PreparedMemoryCompaction { checkpoint: self.compaction, receipt });
                }
                return Err(MemoryCompactionConflict);
            }
            MemoryCompactionPhase::Pending {
                cycle_id: pending_cycle,
                max_records_after: pending_max,
                policy_version: pending_policy,
                ..
            } if cycle_id != pending_cycle || max_records_after != pending_max || policy_version != pending_policy => {
                return Err(MemoryCompactionConflict);
            }
            MemoryCompactionPhase::Pending { .. } | MemoryCompactionPhase::Idle => {}
        }
        let active_digest = self.bank.candidate_store.digest(self.bank.config.capacity)?;
        bail_if!(
            self.compaction.active_generation != self.bank.candidate_store.generation
                || self.compaction.active_digest != active_digest,
            MemoryCompactionConflict
        );
        if matches!(self.compaction.phase, MemoryCompactionPhase::Idle) {
            bail_if!(cycle_id != self.compaction.next_cycle_id, MemoryCompactionConflict);
            self.compaction.next_cycle_id = cycle_id.checked_add(1).ok_or(ContractError::ScalarOutOfRange)?;
            self.compaction.phase = MemoryCompactionPhase::Pending {
                cycle_id,
                input_generation: self.compaction.active_generation,
                input_digest: self.compaction.active_digest,
                max_records_after,
                policy_version,
            };
            self.compaction.validate_contract()?;
        }
        let mut staged_bank = self.bank.clone();
        let receipt = match staged_bank.compact_candidate_records(
            self.organism_id,
            cycle_id,
            max_records_after,
            policy_version,
        ) {
            Ok(receipt) => receipt,
            Err(error) => {
                self.compaction = previous_checkpoint;
                self.staged_bank = None;
                return Err(error);
            }
        };
        let checkpoint = MemoryCompactionCheckpoint {
            phase: MemoryCompactionPhase::Staged {
                cycle_id,
                input_generation: receipt.identity.input_generation,
                output_generation: receipt.output_generation,
                input_digest: receipt.identity.input_digest,
                output_digest: receipt.output_digest,
                receipt,
            },
            ..self.compaction
        };
        if let Err(error) = checkpoint.validate_contract() {
            self.compaction = previous_checkpoint;
            self.staged_bank = None;
            return Err(error);
        }
        self.compaction = checkpoint;
        self.staged_bank = Some(staged_bank);
        Ok(PreparedMemoryCompaction { checkpoint, receipt })
    }
    pub fn commit_compaction(&mut self, prepared: PreparedMemoryCompaction) -> ContractResult<MemoryCompactionReceipt> {
        let conflict = MemoryCompactionConflict;
        if let MemoryCompactionPhase::Committed { receipt, .. } = self.compaction.phase {
            bail_if!(receipt != prepared.receipt, conflict);
            return Ok(receipt);
        }
        prepared.checkpoint.validate_contract()?;
        bail_if!(
            prepared.checkpoint != self.compaction
                || !matches!(prepared.checkpoint.phase, MemoryCompactionPhase::Staged { .. }),
            conflict
        );
        let staged_bank = self.staged_bank.as_ref().ok_or(conflict)?;
        bail_if!(
            prepared.receipt.identity.organism_id_raw != self.organism_id.raw()
                || prepared.receipt.identity.input_generation != self.compaction.active_generation
                || prepared.receipt.identity.input_digest != self.compaction.active_digest
                || self.bank.candidate_store.digest(self.bank.config.capacity)?
                    != prepared.receipt.identity.input_digest
                || staged_bank.candidate_store.digest(staged_bank.config.capacity)? != prepared.receipt.output_digest,
            conflict
        );
        let committed = MemoryCompactionCheckpoint {
            schema_version: MEMORY_RECALL_SCHEMA_VERSION,
            organism_id_raw: self.organism_id.raw(),
            active_generation: prepared.receipt.output_generation,
            active_digest: prepared.receipt.output_digest,
            last_committed_cycle_id: Some(prepared.receipt.identity.cycle_id),
            next_cycle_id: self.compaction.next_cycle_id,
            phase: MemoryCompactionPhase::Committed {
                cycle_id: prepared.receipt.identity.cycle_id,
                output_generation: prepared.receipt.output_generation,
                output_digest: prepared.receipt.output_digest,
                receipt: prepared.receipt,
            },
        };
        committed.validate_contract()?;
        self.bank = self.staged_bank.take().ok_or(conflict)?;
        self.compaction = committed;
        Ok(prepared.receipt)
    }
    pub fn export_active_bank(&self) -> ContractResult<PortableMemoryBankAssetV2> {
        portable_bank_from_memory(self.organism_id, self.profile, &self.bank)
    }
    pub fn export_staged_bank(&self) -> ContractResult<Option<PortableMemoryBankAssetV2>> {
        self.staged_bank.as_ref().map(|b| portable_bank_from_memory(self.organism_id, self.profile, b)).transpose()
    }
    pub fn restore_portable(
        profile: crate::SensorProfileIdentity,
        checkpoint: MemoryCompactionCheckpoint,
        active_asset: PortableMemoryBankAssetV2,
        staged_asset: Option<PortableMemoryBankAssetV2>,
    ) -> ContractResult<Self> {
        let err = InvalidMemoryQuery;
        bail_if!(
            std::iter::once(&active_asset)
                .chain(&staged_asset)
                .any(|asset| asset.schema_version != PORTABLE_MEMORY_BANK_ASSET_SCHEMA_VERSION),
            err
        );
        profile.validate_contract().map_err(|_| err)?;
        checkpoint.validate_contract().map_err(|_| err)?;
        bail_if!(
            active_asset.profile != profile
                || active_asset.organism_id_raw != checkpoint.organism_id_raw
                || staged_asset.as_ref().is_some_and(
                    |asset| asset.profile != profile || asset.organism_id_raw != checkpoint.organism_id_raw
                ),
            err
        );
        let (active_generation, active_digest) = (active_asset.generation, active_asset.active_bank_digest);
        let active_bank = memory_bank_from_portable(active_asset)?;
        let staged_meta = staged_asset.as_ref().map(|asset| (asset.generation, asset.active_bank_digest));
        let staged_bank = staged_asset.map(memory_bank_from_portable).transpose()?;
        bail_if!(staged_bank.as_ref().is_some_and(|bank| bank.config != active_bank.config), err);
        let organism_id = OrganismId(checkpoint.organism_id_raw).validate()?;
        let active_matches =
            active_generation == checkpoint.active_generation && active_digest == checkpoint.active_digest;
        match checkpoint.phase {
            MemoryCompactionPhase::Idle | MemoryCompactionPhase::Committed { .. } => {
                bail_if!(staged_bank.is_some() || !active_matches, err);
                Ok(Self::from_parts(organism_id, profile, active_bank, checkpoint, None))
            }
            MemoryCompactionPhase::Pending { cycle_id, max_records_after, policy_version, .. } => {
                bail_if!(staged_bank.is_some() || !active_matches, err);
                let mut state = Self::from_parts(organism_id, profile, active_bank, checkpoint, None);
                let prepared = state.prepare_compaction(cycle_id, max_records_after, policy_version)?;
                state.commit_compaction(prepared)?;
                Ok(state)
            }
            MemoryCompactionPhase::Staged { cycle_id, output_generation, output_digest, receipt, .. } => {
                let (staged_generation, staged_digest) = staged_meta.ok_or(err)?;
                bail_if!(staged_generation != output_generation || staged_digest != output_digest, err);
                if active_matches {
                    let mut state = Self::from_parts(organism_id, profile, active_bank, checkpoint, staged_bank);
                    state.commit_compaction(PreparedMemoryCompaction { checkpoint, receipt })?;
                    Ok(state)
                } else if active_generation == output_generation && active_digest == output_digest {
                    let committed = MemoryCompactionCheckpoint {
                        active_generation: output_generation,
                        active_digest: output_digest,
                        last_committed_cycle_id: Some(cycle_id),
                        phase: MemoryCompactionPhase::Committed { cycle_id, output_generation, output_digest, receipt },
                        ..checkpoint
                    };
                    committed.validate_contract()?;
                    Ok(Self::from_parts(organism_id, profile, active_bank, committed, None))
                } else {
                    Err(err)
                }
            }
        }
    }
}

impl PortableMemoryRecordV2 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.recompute_digest_with_checked_facts(None)
    }
    // Only internal immutable facts qualify as a proof, and their exact bytes
    // must match this portable record. Public callers always take the cold path.
    fn recompute_digest_with_checked_facts(
        &self,
        checked: Option<&Option<executed_action::CheckedExecutionFacts>>,
    ) -> ContractResult<[u64; 4]> {
        let mut digest = CanonicalDigestBuilder::new(PORTABLE_MEMORY_RECORD_DOMAIN);
        digest.write_u16(self.schema_version);
        digest.write_u64s(&[
            self.memory_id_raw,
            self.organism_id_raw,
            self.sealed_sequence_id_raw,
            self.first_tick_raw,
            self.last_tick_raw,
        ]);
        digest.write_u16s(&[
            self.profile_id_raw,
            self.profile_schema_version,
            self.sensory_abi_version_raw,
            self.query_version_raw,
        ]);
        digest.write_u32(self.action_id_raw);
        digest.write_u8(self.action_kind_raw);
        digest.write_u16(self.family_raw);
        digest.write_u64(self.tracked_object_id_raw);
        for bin in self.target_bins {
            digest.write_i8(bin);
        }
        write_portable_float_bits(&mut digest, &self.query_feature_bits)?;
        write_portable_float_bits(&mut digest, &self.target_latent_bits)?;
        write_portable_float_bits(&mut digest, &self.family_value_bits)?;
        digest.write_f32(portable_float(self.confidence_bits)?)?;
        digest.write_u16(self.salience_q16);
        digest.write_u32(self.observation_count);
        candidate_index::write_outcome_provenance(&mut digest, self.outcome_contact);
        if let Some(checked) = checked {
            bail_if!(
                self.executed_actions_json.as_deref() != checked.as_ref().map(|facts| facts.bytes()),
                InvalidMemoryQuery
            );
            executed_action::write_cached_digest(&mut digest, checked);
        } else {
            executed_action::write_digest(&mut digest, &self.executed_actions_json)?;
        }
        Ok(digest.finish256())
    }
    fn validate_for(&self, organism_id_raw: u64, profile: crate::SensorProfileIdentity) -> ContractResult<()> {
        self.validate_with_checked_facts(organism_id_raw, profile, None)
    }
    fn validate_with_checked_facts(
        &self,
        organism_id_raw: u64,
        profile: crate::SensorProfileIdentity,
        checked: Option<&Option<executed_action::CheckedExecutionFacts>>,
    ) -> ContractResult<()> {
        let err = InvalidMemoryQuery;
        let record_profile = crate::SensorProfileIdentity {
            profile_id: crate::SensorProfileId(self.profile_id_raw),
            profile_schema_version: self.profile_schema_version,
            sensory_abi_version: self.sensory_abi_version_raw,
        };
        record_profile.validate_contract().map_err(|_| err)?;
        MemoryId(self.memory_id_raw).validate()?;
        ExperienceSequenceId(self.sealed_sequence_id_raw).validate()?;
        ActionId(self.action_id_raw).validate()?;
        let kind = ActionKind::try_from_raw(self.action_kind_raw)?;
        let family = CandidateActionFamily::try_from_raw(u8::try_from(self.family_raw).map_err(|_| err)?)?;
        let query_features = portable_floats(&self.query_feature_bits)?;
        let target_latent = portable_floats(&self.target_latent_bits)?;
        let family_value = portable_floats(&self.family_value_bits)?;
        let confidence = portable_float(self.confidence_bits)?;
        crate::reject_if(
            self.schema_version != MEMORY_RECALL_SCHEMA_VERSION
                || self.organism_id_raw != organism_id_raw
                || record_profile != profile
                || self.first_tick_raw > self.last_tick_raw
                || self.observation_count == 0
                || query_features.len() != crate::MEMORY_QUERY_V2_FEATURE_COUNT
                || target_latent.len() != MEMORY_LATENT_V1_COUNT
                || family_value.len() != MEMORY_VALUE_V1_COUNT
                || target_bins(&query_features) != self.target_bins
                || !family.is_compatible_with(kind)
                || (self.outcome_contact.is_some()
                    && (self.tracked_object_id_raw == 0 || family != CandidateActionFamily::Ingest))
                || !(0.0..=1.0).contains(&confidence)
                || self.canonical_digest != self.recompute_digest_with_checked_facts(checked)?,
            err,
        )
    }
}

impl PortableMemoryBankAssetV2 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut digest = CanonicalDigestBuilder::new(PORTABLE_MEMORY_BANK_DOMAIN);
        digest.write_u16(self.schema_version);
        digest.write_u64(self.organism_id_raw);
        digest.write_u16s(&[
            self.profile.profile_id.raw(),
            self.profile.profile_schema_version,
            self.profile.sensory_abi_version,
        ]);
        digest.write_u32s(&[self.capacity, self.max_feature_len, self.max_match_count]);
        digest
            .write_f32s(&[portable_float(self.min_match_score_bits)?, portable_float(self.empty_confidence_bits)?])?;
        digest.write_u64s(&[
            self.generation,
            self.next_memory_id_raw,
            self.last_observed_sequence_id_raw,
            self.merge_count,
            self.eviction_count,
        ]);
        digest.write_seq(&self.records, |d, r| d.write_u64s(&r.canonical_digest));
        digest.write_u64s(&self.active_bank_digest);
        Ok(digest.finish256())
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.validate_with_checked_store(None)
    }
    fn validate_with_checked_store(&self, checked: Option<&CandidateMemoryStoreV2>) -> ContractResult<()> {
        let err = InvalidMemoryQuery;
        self.profile.validate_contract().map_err(|_| err)?;
        OrganismId(self.organism_id_raw).validate()?;
        let config = portable_memory_config(self)?;
        bail_if!(
            self.schema_version != PORTABLE_MEMORY_BANK_ASSET_SCHEMA_VERSION
                || self.records.len() > config.capacity
                || self.next_memory_id_raw == 0
                || (!self.records.is_empty() && self.last_observed_sequence_id_raw == 0),
            err
        );
        let mut previous_id = 0;
        for record in &self.records {
            if let Some(store) = checked {
                let original = store.records.get(&record.memory_id_raw).ok_or(err)?;
                record.validate_with_checked_facts(
                    self.organism_id_raw,
                    self.profile,
                    Some(&original.executed_actions_json),
                )?;
            } else {
                record.validate_for(self.organism_id_raw, self.profile)?;
            }
            bail_if!(
                record.memory_id_raw <= previous_id
                    || record.memory_id_raw >= self.next_memory_id_raw
                    || record.sealed_sequence_id_raw > self.last_observed_sequence_id_raw,
                err
            );
            previous_id = record.memory_id_raw;
        }
        crate::reject_if(self.canonical_digest != self.recompute_canonical_digest()?, err)
    }
}

fn portable_bank_from_memory(
    organism_id: OrganismId,
    profile: crate::SensorProfileIdentity,
    bank: &MemoryBank,
) -> ContractResult<PortableMemoryBankAssetV2> {
    let err = InvalidMemoryQuery;
    organism_id.validate()?;
    profile.validate_contract()?;
    bank.config.validate_contract()?;
    bank.candidate_store.validate_for_capacity(bank.config.capacity)?;
    let mut records = Vec::with_capacity(bank.candidate_store.records.len());
    for record in bank.candidate_store.records.values() {
        let mut portable = PortableMemoryRecordV2 {
            schema_version: record.schema_version,
            memory_id_raw: record.memory_id.raw(),
            organism_id_raw: record.organism_id_raw,
            sealed_sequence_id_raw: record.source_sequence_id.raw(),
            first_tick_raw: record.first_tick.raw(),
            last_tick_raw: record.last_tick.raw(),
            profile_id_raw: record.profile_id_raw,
            profile_schema_version: record.profile_schema_version,
            sensory_abi_version_raw: record.sensory_abi_version_raw,
            query_version_raw: record.query_version_raw,
            action_id_raw: record.action_id_raw,
            action_kind_raw: record.action_kind_raw,
            family_raw: record.family_raw,
            tracked_object_id_raw: record.tracked_object_id_raw,
            target_bins: target_bins(&record.query_features),
            query_feature_bits: record.query_features.iter().copied().map(portable_float_bits).collect(),
            target_latent_bits: record.target_latent.iter().copied().map(portable_float_bits).collect(),
            family_value_bits: record.family_value.iter().copied().map(portable_float_bits).collect(),
            confidence_bits: portable_float_bits(record.confidence),
            salience_q16: record.salience_q16,
            observation_count: record.observation_count,
            canonical_digest: [0; 4],
            outcome_contact: record.outcome_contact,
            executed_actions_json: record.executed_actions_json.as_ref().map(|facts| facts.bytes().to_vec()),
        };
        portable.canonical_digest =
            portable.recompute_digest_with_checked_facts(Some(&record.executed_actions_json))?;
        portable.validate_with_checked_facts(organism_id.raw(), profile, Some(&record.executed_actions_json))?;
        records.push(portable);
    }
    let last_observed_sequence_id_raw =
        bank.candidate_store.last_sequence_by_organism.get(&organism_id.raw()).copied().unwrap_or(0);
    bail_if!(
        bank.candidate_store.last_sequence_by_organism.len() > usize::from(last_observed_sequence_id_raw != 0),
        err
    );
    let mut asset = PortableMemoryBankAssetV2 {
        schema_version: PORTABLE_MEMORY_BANK_ASSET_SCHEMA_VERSION,
        organism_id_raw: organism_id.raw(),
        profile,
        capacity: u32::try_from(bank.config.capacity).map_err(|_| err)?,
        max_feature_len: u32::try_from(bank.config.max_feature_len).map_err(|_| err)?,
        max_match_count: u32::try_from(bank.config.max_match_count).map_err(|_| err)?,
        min_match_score_bits: portable_float_bits(bank.config.min_match_score),
        empty_confidence_bits: portable_float_bits(bank.config.empty_confidence.raw()),
        generation: bank.candidate_store.generation,
        next_memory_id_raw: bank.candidate_store.next_memory_id,
        last_observed_sequence_id_raw,
        merge_count: bank.candidate_store.merge_count,
        eviction_count: bank.candidate_store.eviction_count,
        records,
        active_bank_digest: bank.candidate_store.digest(bank.config.capacity)?,
        canonical_digest: [0; 4],
    };
    asset.canonical_digest = asset.recompute_canonical_digest()?;
    asset.validate_with_checked_store(Some(&bank.candidate_store))?;
    Ok(asset)
}

fn memory_bank_from_portable(asset: PortableMemoryBankAssetV2) -> ContractResult<MemoryBank> {
    let err = InvalidMemoryQuery;
    asset.validate_contract().map_err(|_| err)?;
    let config = portable_memory_config(&asset)?;
    let mut records = std::collections::BTreeMap::new();
    for portable in &asset.records {
        let query_features = portable_floats(&portable.query_feature_bits)?;
        let target_latent: [f32; MEMORY_LATENT_V1_COUNT] =
            portable_floats(&portable.target_latent_bits)?.try_into().map_err(|_| err)?;
        let family_value: [f32; MEMORY_VALUE_V1_COUNT] =
            portable_floats(&portable.family_value_bits)?.try_into().map_err(|_| err)?;
        let record = CandidateMemoryRecordV2 {
            schema_version: portable.schema_version,
            memory_id: MemoryId(portable.memory_id_raw),
            organism_id_raw: portable.organism_id_raw,
            source_sequence_id: ExperienceSequenceId(portable.sealed_sequence_id_raw),
            first_tick: Tick::new(portable.first_tick_raw),
            last_tick: Tick::new(portable.last_tick_raw),
            profile_id_raw: portable.profile_id_raw,
            profile_schema_version: portable.profile_schema_version,
            sensory_abi_version_raw: portable.sensory_abi_version_raw,
            query_version_raw: portable.query_version_raw,
            action_id_raw: portable.action_id_raw,
            action_kind_raw: portable.action_kind_raw,
            family_raw: portable.family_raw,
            tracked_object_id_raw: portable.tracked_object_id_raw,
            query_features,
            target_latent,
            family_value,
            confidence: portable_float(portable.confidence_bits)?,
            salience_q16: portable.salience_q16,
            observation_count: portable.observation_count,
            outcome_contact: portable.outcome_contact,
            executed_actions_json: portable
                .executed_actions_json
                .clone()
                .map(executed_action::CheckedExecutionFacts::from_bytes)
                .transpose()?,
        };
        record.validate_contract()?;
        records.insert(record.memory_id.raw(), record);
    }
    let mut last_sequence_by_organism = std::collections::BTreeMap::new();
    if asset.last_observed_sequence_id_raw != 0 {
        last_sequence_by_organism.insert(asset.organism_id_raw, asset.last_observed_sequence_id_raw);
    }
    let mut candidate_store = CandidateMemoryStoreV2 {
        generation: asset.generation,
        next_memory_id: asset.next_memory_id_raw,
        merge_count: asset.merge_count,
        eviction_count: asset.eviction_count,
        records,
        digest_cache: candidate_index::DigestCache::default(),
        last_sequence_by_organism,
        execution_index: Vec::new(),
        buckets: Default::default(),
    };
    candidate_store.validate_for_capacity(config.capacity)?;
    bail_if!(candidate_store.digest(config.capacity)? != asset.active_bank_digest, err);
    candidate_store.rebuild_indices();
    Ok(MemoryBank { config, candidate_store })
}

fn portable_memory_config(asset: &PortableMemoryBankAssetV2) -> ContractResult<MemoryBankConfig> {
    let err = InvalidMemoryQuery;
    MemoryBankConfig::new(
        usize::try_from(asset.capacity).map_err(|_| err)?,
        usize::try_from(asset.max_feature_len).map_err(|_| err)?,
        usize::try_from(asset.max_match_count).map_err(|_| err)?,
        portable_float(asset.min_match_score_bits)?,
        Confidence::new(portable_float(asset.empty_confidence_bits)?)?,
    )
    .map_err(|_| err)
}

fn portable_float_bits(value: f32) -> u32 {
    // Match canonical digests: signed zero is valid live state but has one
    // portable encoding. Keep import validation strict about that encoding.
    if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn portable_float(bits: u32) -> ContractResult<f32> {
    let value = f32::from_bits(bits);
    bail_if!(!value.is_finite() || bits == (-0.0_f32).to_bits(), InvalidMemoryQuery);
    Ok(value)
}

fn portable_floats(bits: &[u32]) -> ContractResult<Vec<f32>> {
    bits.iter().copied().map(portable_float).collect()
}

fn write_portable_float_bits(digest: &mut CanonicalDigestBuilder, bits: &[u32]) -> ContractResult<()> {
    digest.write_sequence_len(bits.len());
    for &value in bits {
        digest.write_f32(portable_float(value)?)?;
    }
    Ok(())
}
