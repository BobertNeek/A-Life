//! Portable, digest-checked GPU-brain checkpoint records.

use alife_core::predictive::GroundedSuccessorPredictor;
use alife_core::sleep::SleepWorkReceipt;
use alife_core::{
    AttentionFrame, BrainActivityPolicyV1, BrainCapacityClass, BrainClassId, CandidateFeatureDigest,
    CanonicalDigestBuilder, CognitiveContextFrame, CognitiveWorkReceipt, ConsolidationState, ContractError,
    ContractError::{ConsolidationGenerationMismatch, InvalidMemoryQuery},
    ContractResult, DendriticBranchSet, LanguageGroundingLedger, LegacyNano512CompatibilityReceipt,
    MemoryCompactionCheckpoint, MemoryCompactionPhase, MemorySidecarState, MotorCommandBundle, OrganismId,
    OutcomeCreditReplayKey, PassiveLifeStatistics, PerceptionFrameDigest, PhenotypeHash,
    PortableTopologySidecarAssetV1, ReplayEligibilitySample, ReplaySynapseSpan, SensorProfileIdentity,
    SleepConsolidationReport, SleepReplayEvent, SleepState, StructuralEditBatch, StructuralPlasticityState, Tick,
    TopologyCounts, TopologySidecar, Validate, MAX_CANDIDATES_PER_REGION, MAX_REGIONS_PER_STATE,
    MAX_REPLAY_CAPTURE_SYNAPSES, MAX_STRUCTURAL_EDGES,
};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize};

use crate::TrackedObjectRegistrySaveState;

use super::{
    gpu_brain_vnext::{GpuBackendProvenanceSave, ThrottleReplaySaveState},
    AssetManifest, PersistenceError, PortableAssetDigest,
};

pub const GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION: u16 = 6;
pub const GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION: u16 = 2;
pub const MEMORY_SIDECAR_SAVE_SCHEMA_VERSION: u16 = 1;
pub const TOPOLOGY_SIDECAR_SAVE_SCHEMA_VERSION: u16 = 1;
pub const RETAINED_LEARNING_RECOVERY_SAVE_SCHEMA_VERSION: u16 = 2;
pub const GPU_BRAIN_WEIGHT_LAYER_LIFETIME: u16 = 1;
pub const GPU_BRAIN_WEIGHT_LAYER_FAST: u16 = 2;
pub const GPU_BRAIN_HOMEOSTASIS_LANES_PER_NEURON: u16 = 2;
pub const V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION: u16 = 1;
pub const V11_DURABLE_FOUNDER_COGNITIVE_STATE_SCHEMA_VERSION: u16 = 1;

const ACTIVATION_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-ACTIVATION-BANKS-V1";
const HOMEOSTASIS_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-NEURON-HOMEOSTASIS-V1";
const WEIGHT_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-DUAL-WEIGHT-BANK-V1";
const ELIGIBILITY_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-ELIGIBILITY-BANKS-V1";
const REPLAY_JOURNAL_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-REPLAY-JOURNAL-V1";

fn check_schema(schema: &'static str, expected: u16, actual: u16) -> Result<(), PersistenceError> {
    if actual == expected {
        Ok(())
    } else {
        Err(PersistenceError::SchemaVersion { schema, expected, actual })
    }
}
fn check_cg(cond: bool) -> ContractResult<()> {
    if cond {
        Ok(())
    } else {
        Err(ConsolidationGenerationMismatch)
    }
}

macro_rules! json_codec {
    ($ty:ty) => {
        impl $ty {
            pub fn encode(&self) -> Result<Vec<u8>, PersistenceError> {
                self.validate()?;
                Ok(serde_json::to_vec(self)?)
            }
            pub fn decode(bytes: &[u8]) -> Result<Self, PersistenceError> {
                let candidate: Self = serde_json::from_slice(bytes)?;
                candidate.validate()?;
                Ok(candidate)
            }
        }
    };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExactCognitiveCheckpointState {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub checkpoint_tick: Tick,
    pub cognitive_context: CognitiveContextFrame,
    pub predictor: GroundedSuccessorPredictor,
    pub selected_motor_bundle: Option<MotorCommandBundle>,
    pub cognitive_work: CognitiveWorkReceipt,
    pub sleep_state: SleepState,
    pub last_sleep_work: Option<SleepWorkReceipt>,
    pub dendritic_branches: DendriticBranchSet,
    pub structural_plasticity: StructuralPlasticityState,
    pub structural_edit_receipts: Vec<StructuralEditBatch>,
    pub last_sleep_report: Option<SleepConsolidationReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_cognition: Option<alife_core::RuntimeCognitionCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub private_training_sampling: Option<Vec<u8>>,
}

json_codec!(ExactCognitiveCheckpointState);

impl ExactCognitiveCheckpointState {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        check_schema(
            "alife.v11.exact_cognitive_state.v1",
            V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
            self.schema_version,
        )?;
        bail_if!(
            self.private_training_sampling.as_ref().is_some_and(|b| b.len() > 4096),
            ContractError::InvalidDecisionEvidence.into()
        );
        self.organism_id.validate()?;
        if let Some(cognition) = &self.runtime_cognition {
            cognition.validate_for(self.organism_id, self.checkpoint_tick)?;
        }
        self.cognitive_context.validate_contract()?;
        bail_if!(
            self.cognitive_context.organism_id != self.organism_id
                || self.cognitive_context.world_tick != self.checkpoint_tick,
            ContractError::BrainOwnershipMismatch.into()
        );
        self.predictor.validate_contract()?;
        if let Some(bundle) = &self.selected_motor_bundle {
            bundle.validate_contract()?;
            bail_if!(
                bundle.organism_id != self.organism_id || bundle.tick != self.checkpoint_tick,
                ContractError::BrainOwnershipMismatch.into()
            );
        }
        self.cognitive_work.validate_contract()?;
        self.sleep_state.validate_contract()?;
        validate_dendritic_branches(&self.dendritic_branches)?;
        validate_structural_plasticity(&self.structural_plasticity)?;
        bail_if!(self.structural_edit_receipts.len() > 64, ContractError::InvalidSparseProjectionSchema.into());
        for r in &self.structural_edit_receipts {
            r.validate_contract()?;
        }
        if let Some(work) = &self.last_sleep_work {
            work.validate_contract()?;
        }
        if let Some(report) = &self.last_sleep_report {
            report.validate_contract()?;
            bail_if!(report.tick.raw() > self.checkpoint_tick.raw(), ContractError::NonMonotonicTick.into());
        }
        Ok(())
    }
    pub fn to_durable_founder(&self) -> Result<DurableFounderCognitiveState, PersistenceError> {
        self.validate()?;
        Ok(DurableFounderCognitiveState {
            schema_version: V11_DURABLE_FOUNDER_COGNITIVE_STATE_SCHEMA_VERSION,
            source_organism_id: self.organism_id,
            source_checkpoint_tick: self.checkpoint_tick,
            predictor: self.predictor.for_promoted_founder(),
            dendritic_branches: self.dendritic_branches.clone(),
            structural_plasticity: self.structural_plasticity.for_promoted_founder(),
        })
    }
    pub const fn attention(&self) -> &AttentionFrame {
        &self.cognitive_context.attention
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DurableFounderCognitiveState {
    pub schema_version: u16,
    pub source_organism_id: OrganismId,
    pub source_checkpoint_tick: Tick,
    pub predictor: GroundedSuccessorPredictor,
    pub dendritic_branches: DendriticBranchSet,
    pub structural_plasticity: StructuralPlasticityState,
}

json_codec!(DurableFounderCognitiveState);

impl DurableFounderCognitiveState {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        check_schema(
            "alife.v11.durable_founder_cognitive_state.v1",
            V11_DURABLE_FOUNDER_COGNITIVE_STATE_SCHEMA_VERSION,
            self.schema_version,
        )?;
        self.source_organism_id.validate()?;
        self.predictor.validate_contract()?;
        validate_dendritic_branches(&self.dendritic_branches)?;
        validate_structural_plasticity(&self.structural_plasticity)
    }
}

fn validate_dendritic_branches(branches: &DendriticBranchSet) -> Result<(), PersistenceError> {
    bail_if!(
        DendriticBranchSet::new(branches.branches().to_vec())? != *branches,
        ContractError::InvalidSparseProjectionSchema.into()
    );
    Ok(())
}

fn validate_structural_plasticity(state: &StructuralPlasticityState) -> Result<(), PersistenceError> {
    let decoded: StructuralPlasticityState = serde_json::from_slice(&serde_json::to_vec(state)?)?;
    bail_if!(
        decoded != *state
            || state.candidate_count() > MAX_CANDIDATES_PER_REGION * MAX_REGIONS_PER_STATE
            || state.connection_count() > MAX_STRUCTURAL_EDGES,
        ContractError::InvalidSparseProjectionSchema.into()
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBrainAssetRef {
    pub asset_id: String,
    pub digest: PortableAssetDigest,
}

impl GpuBrainAssetRef {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        bail_if!(
            self.asset_id.trim().is_empty() || self.asset_id.len() > 256 || self.asset_id.chars().any(char::is_control),
            PersistenceError::InvalidAssetManifest {
                asset_id: self.asset_id.clone(),
                message: "GPU brain asset id must be non-empty, bounded UTF-8",
            }
        );
        self.digest.validate_format()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySidecarSaveSummary {
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub profile: SensorProfileIdentity,
    pub capacity: u32,
    pub record_count: u32,
    pub merge_count: u64,
    pub eviction_count: u64,
    pub compaction_count: u64,
    pub active_generation: u64,
    pub active_digest: [u64; 4],
}

impl MemorySidecarSaveSummary {
    fn validate_for(&self, organism_id: OrganismId, profile: SensorProfileIdentity) -> Result<(), PersistenceError> {
        self.profile.validate_contract()?;
        bail_if!(
            self.schema_version != MEMORY_SIDECAR_SAVE_SCHEMA_VERSION
                || self.organism_id_raw != organism_id.raw()
                || self.profile != profile
                || self.capacity == 0
                || self.record_count > self.capacity
                || self.active_digest == [0; 4],
            InvalidMemoryQuery.into()
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCompactionSaveState {
    pub checkpoint: MemoryCompactionCheckpoint,
    pub active_bank_asset: GpuBrainAssetRef,
    pub staged_bank_asset: Option<GpuBrainAssetRef>,
}

impl MemoryCompactionSaveState {
    fn validate_for(&self, summary: &MemorySidecarSaveSummary) -> Result<(), PersistenceError> {
        self.checkpoint.validate_contract()?;
        self.active_bank_asset.validate()?;
        if let Some(asset) = &self.staged_bank_asset {
            asset.validate()?;
        }
        if self.checkpoint.organism_id_raw != summary.organism_id_raw {
            return Err(InvalidMemoryQuery.into());
        }
        let matches_active = self.checkpoint.active_generation == summary.active_generation
            && self.checkpoint.active_digest == summary.active_digest;
        let valid = match self.checkpoint.phase {
            MemoryCompactionPhase::Idle
            | MemoryCompactionPhase::Pending { .. }
            | MemoryCompactionPhase::Committed { .. } => matches_active && self.staged_bank_asset.is_none(),
            MemoryCompactionPhase::Staged {
                input_generation, output_generation, input_digest, output_digest, ..
            } => {
                self.staged_bank_asset.is_some()
                    && ((summary.active_generation, summary.active_digest) == (input_generation, input_digest)
                        || (summary.active_generation, summary.active_digest) == (output_generation, output_digest))
            }
        };
        if valid {
            Ok(())
        } else {
            Err(ContractError::MemoryCompactionConflict.into())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedLearningRecoverySaveState {
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub pending: PendingEligibilityCheckpoint,
    pub sealed_patch_asset: GpuBrainAssetRef,
    pub neural_receptor_frame_asset: GpuBrainAssetRef,
    pub attempts: u8,
    pub last_error_code: String,
}

impl RetainedLearningRecoverySaveState {
    fn validate_for(&self, organism_id: OrganismId) -> Result<(), PersistenceError> {
        self.pending.validate_contract()?;
        self.sealed_patch_asset.validate()?;
        self.neural_receptor_frame_asset.validate()?;
        bail_if!(
            self.schema_version != RETAINED_LEARNING_RECOVERY_SAVE_SCHEMA_VERSION
                || self.organism_id_raw != organism_id.raw()
                || !matches!(
                    self.last_error_code.as_str(),
                    "learning-evidence-mismatch" | "neural-backend-unavailable" | "other-contract-failure"
                ),
            ContractError::LearningEvidenceMismatch.into()
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySidecarSaveState {
    pub summary: MemorySidecarSaveSummary,
    pub compaction: MemoryCompactionSaveState,
    pub retained_learning: Option<RetainedLearningRecoverySaveState>,
}

impl MemorySidecarSaveState {
    pub fn from_sidecar(
        sidecar: &MemorySidecarState,
        active_bank_asset: GpuBrainAssetRef,
        staged_bank_asset: Option<GpuBrainAssetRef>,
        retained_learning: Option<RetainedLearningRecoverySaveState>,
    ) -> Result<Self, PersistenceError> {
        let active = sidecar.export_active_bank()?;
        if sidecar.export_staged_bank()?.is_some() != staged_bank_asset.is_some() {
            return Err(ContractError::MemoryCompactionConflict.into());
        }
        let checkpoint = *sidecar.compaction_checkpoint();
        let state = Self {
            summary: MemorySidecarSaveSummary {
                schema_version: MEMORY_SIDECAR_SAVE_SCHEMA_VERSION,
                organism_id_raw: sidecar.organism_id().raw(),
                profile: sidecar.profile(),
                capacity: active.capacity,
                record_count: u32::try_from(active.records.len())
                    .map_err(|_| PersistenceError::Contract(InvalidMemoryQuery))?,
                merge_count: active.merge_count,
                eviction_count: active.eviction_count,
                compaction_count: checkpoint.last_committed_cycle_id.unwrap_or(0),
                active_generation: active.generation,
                active_digest: active.active_bank_digest,
            },
            compaction: MemoryCompactionSaveState { checkpoint, active_bank_asset, staged_bank_asset },
            retained_learning,
        };
        state.validate_for(sidecar.organism_id(), sidecar.profile())?;
        Ok(state)
    }
    pub fn validate_for(
        &self,
        organism_id: OrganismId,
        profile: SensorProfileIdentity,
    ) -> Result<(), PersistenceError> {
        self.summary.validate_for(organism_id, profile)?;
        self.compaction.validate_for(&self.summary)?;
        if let Some(recovery) = &self.retained_learning {
            recovery.validate_for(organism_id)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologySidecarSaveSummary {
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub profile: SensorProfileIdentity,
    pub counts: TopologyCounts,
    pub next_concept_id_raw: u64,
    pub next_edge_id_raw: u64,
    pub next_simplex_id_raw: u64,
    pub next_gap_id_raw: u64,
    pub max_bindings_per_kind: u32,
    pub has_last_observation: bool,
    pub last_observed_sequence_id_raw: u64,
    pub last_observed_key_digest: [u64; 4],
    pub degradation_count: u64,
    pub replay_rejection_count: u64,
    pub canonical_digest: [u64; 4],
    pub summary_asset: GpuBrainAssetRef,
}

impl TopologySidecarSaveSummary {
    pub fn from_sidecar(sidecar: &TopologySidecar, summary_asset: GpuBrainAssetRef) -> Result<Self, PersistenceError> {
        Self::from_asset(&sidecar.export_portable()?, summary_asset)
    }
    pub fn from_asset(
        asset: &PortableTopologySidecarAssetV1,
        summary_asset: GpuBrainAssetRef,
    ) -> Result<Self, PersistenceError> {
        asset.validate_contract()?;
        let as_u32 = |n: usize| u32::try_from(n).map_err(|_| PersistenceError::Contract(InvalidMemoryQuery));
        let state = Self {
            schema_version: TOPOLOGY_SIDECAR_SAVE_SCHEMA_VERSION,
            organism_id_raw: asset.organism_id_raw,
            profile: asset.profile,
            counts: TopologyCounts {
                concepts: as_u32(asset.concepts.len())?,
                edges: as_u32(asset.edges.len())?,
                simplexes: as_u32(asset.simplexes.len())?,
                unresolved_gaps: as_u32(asset.gaps.len())?,
            },
            next_concept_id_raw: asset.next_concept_id_raw,
            next_edge_id_raw: asset.next_edge_id_raw,
            next_simplex_id_raw: asset.next_simplex_id_raw,
            next_gap_id_raw: asset.next_gap_id_raw,
            max_bindings_per_kind: asset.max_bindings_per_kind,
            has_last_observation: asset.last_observed_sequence_id_raw != 0,
            last_observed_sequence_id_raw: asset.last_observed_sequence_id_raw,
            last_observed_key_digest: asset.last_observed_key_digest,
            degradation_count: asset.degradation_count,
            replay_rejection_count: asset.replay_rejection_count,
            canonical_digest: asset.canonical_digest,
            summary_asset,
        };
        state.validate_for(OrganismId(asset.organism_id_raw), asset.profile)?;
        Ok(state)
    }
    pub fn validate_for(
        &self,
        organism_id: OrganismId,
        profile: SensorProfileIdentity,
    ) -> Result<(), PersistenceError> {
        self.profile.validate_contract()?;
        self.summary_asset.validate()?;
        let obs_ok = self.has_last_observation == (self.last_observed_sequence_id_raw != 0)
            && self.has_last_observation == (self.last_observed_key_digest != [0; 4]);
        bail_if!(
            self.schema_version != TOPOLOGY_SIDECAR_SAVE_SCHEMA_VERSION
                || self.organism_id_raw != organism_id.raw()
                || self.profile != profile
                || self.next_concept_id_raw == 0
                || self.next_edge_id_raw == 0
                || self.next_simplex_id_raw == 0
                || self.next_gap_id_raw == 0
                || self.max_bindings_per_kind == 0
                || !obs_ok
                || self.canonical_digest == [0; 4],
            InvalidMemoryQuery.into()
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableActivationBanksV1 {
    pub schema_version: u16,
    pub phenotype_hash: PhenotypeHash,
    pub neuron_count: u32,
    pub active_side: u8,
    pub logical_dispatch_generation: u64,
    pub activation_a_bits: Vec<u32>,
    pub activation_b_bits: Vec<u32>,
    pub canonical_digest: [u64; 4],
}

impl PortableActivationBanksV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(ACTIVATION_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u32(self.neuron_count);
        d.write_u8(self.active_side);
        d.write_u64(self.logical_dispatch_generation);
        write_float_bits(&mut d, &self.activation_a_bits)?;
        write_float_bits(&mut d, &self.activation_b_bits)?;
        Ok(d.finish256())
    }
    pub fn validate(&self) -> ContractResult<()> {
        let n = checked_count(self.neuron_count)?;
        check_cg(
            self.schema_version == GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
                && self.phenotype_hash != PhenotypeHash([0; 4])
                && self.active_side <= 1
                && self.logical_dispatch_generation > 0
                && self.activation_a_bits.len() == n
                && self.activation_b_bits.len() == n
                && self.canonical_digest == self.recompute_canonical_digest()?,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableNeuronHomeostasisV1 {
    pub schema_version: u16,
    pub phenotype_hash: PhenotypeHash,
    pub neuron_count: u32,
    pub lanes_per_neuron: u16,
    pub value_bits: Vec<u32>,
    pub canonical_digest: [u64; 4],
}

impl PortableNeuronHomeostasisV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(HOMEOSTASIS_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u32(self.neuron_count);
        d.write_u16(self.lanes_per_neuron);
        write_float_bits(&mut d, &self.value_bits)?;
        Ok(d.finish256())
    }
    pub fn validate(&self) -> ContractResult<()> {
        let expected = checked_count(self.neuron_count)?
            .checked_mul(usize::from(GPU_BRAIN_HOMEOSTASIS_LANES_PER_NEURON))
            .ok_or(ConsolidationGenerationMismatch)?;
        check_cg(
            self.schema_version == GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
                && self.phenotype_hash != PhenotypeHash([0; 4])
                && self.lanes_per_neuron == GPU_BRAIN_HOMEOSTASIS_LANES_PER_NEURON
                && self.value_bits.len() == expected
                && self.canonical_digest == self.recompute_canonical_digest()?,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableDualWeightBankV1 {
    pub schema_version: u16,
    pub layer_raw: u16,
    pub phenotype_hash: PhenotypeHash,
    pub synapse_count: u32,
    pub active_generation: u64,
    pub active_bank: u8,
    pub bank_0_bits: Vec<u32>,
    pub bank_1_bits: Vec<u32>,
    pub canonical_digest: [u64; 4],
}

impl PortableDualWeightBankV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(WEIGHT_DIGEST_DOMAIN);
        d.write_u16s(&[self.schema_version, self.layer_raw]);
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u32(self.synapse_count);
        d.write_u64(self.active_generation);
        d.write_u8(self.active_bank);
        write_float_bits(&mut d, &self.bank_0_bits)?;
        write_float_bits(&mut d, &self.bank_1_bits)?;
        Ok(d.finish256())
    }
    pub fn validate(&self) -> ContractResult<()> {
        let n = checked_count(self.synapse_count)?;
        check_cg(
            self.schema_version == GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
                && matches!(self.layer_raw, GPU_BRAIN_WEIGHT_LAYER_LIFETIME | GPU_BRAIN_WEIGHT_LAYER_FAST)
                && self.phenotype_hash != PhenotypeHash([0; 4])
                && self.active_generation > 0
                && self.active_bank <= 1
                && self.bank_0_bits.len() == n
                && self.bank_1_bits.len() == n
                && self.canonical_digest == self.recompute_canonical_digest()?,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableEligibilityBanksV1 {
    pub schema_version: u16,
    pub phenotype_hash: PhenotypeHash,
    pub recurrent_count: u32,
    pub decoder_count: u32,
    pub active_generation: u64,
    pub inactive_generation: u64,
    pub active_bank: u8,
    pub recurrent_bank_0_bits: Vec<u32>,
    pub recurrent_bank_1_bits: Vec<u32>,
    pub decoder_bank_0_bits: Vec<u32>,
    pub decoder_bank_1_bits: Vec<u32>,
    pub canonical_digest: [u64; 4],
}

impl PortableEligibilityBanksV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(ELIGIBILITY_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u32s(&[self.recurrent_count, self.decoder_count]);
        d.write_u64s(&[self.active_generation, self.inactive_generation]);
        d.write_u8(self.active_bank);
        for bank in [
            &self.recurrent_bank_0_bits,
            &self.recurrent_bank_1_bits,
            &self.decoder_bank_0_bits,
            &self.decoder_bank_1_bits,
        ] {
            write_float_bits(&mut d, bank)?;
        }
        Ok(d.finish256())
    }
    pub fn validate(&self) -> ContractResult<()> {
        let (rc, dc) = (checked_count(self.recurrent_count)?, checked_count(self.decoder_count)?);
        check_cg(
            self.schema_version == GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
                && self.phenotype_hash != PhenotypeHash([0; 4])
                && self.active_generation > 0
                && (self.inactive_generation == 0
                    || Some(self.inactive_generation) == self.active_generation.checked_add(1))
                && self.active_bank <= 1
                && self.recurrent_bank_0_bits.len() == rc
                && self.recurrent_bank_1_bits.len() == rc
                && self.decoder_bank_0_bits.len() == dc
                && self.decoder_bank_1_bits.len() == dc
                && self.canonical_digest == self.recompute_canonical_digest()?,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortableReplayJournalV1 {
    pub schema_version: u16,
    pub phenotype_hash: PhenotypeHash,
    pub replay_capture_plan_digest: [u64; 4],
    pub generation: u64,
    pub cursor: u32,
    pub event_count: u32,
    pub event_capacity: u32,
    pub sample_capacity: u32,
    pub events: Vec<SleepReplayEvent>,
    pub synapse_spans: Vec<ReplaySynapseSpan>,
    pub eligibility_samples: Vec<ReplayEligibilitySample>,
    pub canonical_digest: [u64; 4],
}

impl PortableReplayJournalV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(REPLAY_JOURNAL_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u64s(&self.replay_capture_plan_digest);
        d.write_u64(self.generation);
        d.write_u32s(&[self.cursor, self.event_count, self.event_capacity, self.sample_capacity]);
        d.try_write_seq(&self.events, write_replay_event)?;
        d.write_seq(&self.synapse_spans, |d, s| {
            d.write_u32s(&[s.local_synapse_id, s.sample_start, s.sample_count, s.reserved]);
        });
        d.write_seq(&self.eligibility_samples, |d, s| {
            d.write_u16(s.event_index);
            d.write_i16(s.eligibility_q15);
        });
        Ok(d.finish256())
    }
    pub fn validate(&self) -> ContractResult<()> {
        let cg = || ConsolidationGenerationMismatch;
        let span_count = u32::try_from(self.synapse_spans.len()).map_err(|_| cg())?;
        let expected_cap = self.event_capacity.checked_mul(span_count).ok_or_else(cg)?;
        let expected_live = self.event_count.checked_mul(span_count).ok_or_else(cg)?;
        check_cg(
            self.schema_version == GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION
                && self.phenotype_hash != PhenotypeHash([0; 4])
                && self.replay_capture_plan_digest != [0; 4]
                && self.generation > 0
                && (1..=65_536).contains(&self.event_capacity)
                && self.event_count <= self.event_capacity
                && self.cursor < self.event_capacity
                && (self.event_count == self.event_capacity || self.cursor == self.event_count)
                && self.events.len() == checked_count_allow_zero(self.event_count)?
                && (1..=MAX_REPLAY_CAPTURE_SYNAPSES).contains(&span_count)
                && self.sample_capacity == expected_cap
                && self.eligibility_samples.len() == checked_count_allow_zero(expected_live)?
                && self.events.windows(2).all(|p| p[0].sequence_id.raw() < p[1].sequence_id.raw())
                && self.events.iter().all(|e| validate_replay_event(e).is_ok())
                && self.synapse_spans.windows(2).all(|p| p[0].local_synapse_id < p[1].local_synapse_id),
        )?;
        let mut expected_start = 0_u32;
        for span in &self.synapse_spans {
            check_cg(
                span.reserved == 0 && span.sample_start == expected_start && span.sample_count == self.event_count,
            )?;
            let end = span.sample_start.checked_add(span.sample_count).ok_or_else(cg)?;
            let samples = self
                .eligibility_samples
                .get(checked_count_allow_zero(span.sample_start)?..checked_count_allow_zero(end)?)
                .ok_or_else(cg)?;
            check_cg(
                samples.iter().enumerate().all(|(i, s)| s.event_index as usize == i && s.eligibility_q15 != i16::MIN),
            )?;
            expected_start = end;
        }
        check_cg(expected_start == expected_live && self.canonical_digest == self.recompute_canonical_digest()?)
    }
}

pub use alife_core::checkpoint::PendingEligibilityCheckpoint;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSleepAssetState {
    pub replay_batch: Option<GpuBrainAssetRef>,
    pub lifetime_staging: Option<GpuBrainAssetRef>,
    pub fast_staging: Option<GpuBrainAssetRef>,
    pub eligibility_staging: Option<GpuBrainAssetRef>,
    pub replay_journal_staging: Option<GpuBrainAssetRef>,
}

impl GpuSleepAssetState {
    fn staging_slots(&self) -> [&Option<GpuBrainAssetRef>; 4] {
        [&self.lifetime_staging, &self.fast_staging, &self.eligibility_staging, &self.replay_journal_staging]
    }
    fn validate_refs(&self) -> Result<(), PersistenceError> {
        for asset in std::iter::once(&self.replay_batch).chain(self.staging_slots()).filter_map(Option::as_ref) {
            asset.validate()?;
        }
        Ok(())
    }
    fn has_any_staging(&self) -> bool {
        self.staging_slots().iter().any(|s| s.is_some())
    }
    fn has_all_staging(&self) -> bool {
        self.staging_slots().iter().all(|s| s.is_some())
    }
}

alife_core::validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct GpuBrainSaveState {
        pub schema_version: u16,
        pub organism_id: OrganismId,
        pub phenotype_hash: PhenotypeHash,
        pub capacity_class_id: BrainClassId,
        pub sensor_profile: SensorProfileIdentity,
        pub immutable_phenotype: GpuBrainAssetRef,
        pub phenotype_compiler_inputs: GpuBrainAssetRef,
        #[serde(default)]
        pub live_structural_topology: Option<GpuBrainAssetRef>,
        pub legacy_nano512_compatibility_receipt: Option<LegacyNano512CompatibilityReceipt>,
        pub active_weight_generation: u64,
        pub active_weight_bank: u8,
        pub active_eligibility_bank: u8,
        pub learning_transaction_generation: u64,
        pub lifetime_weights: GpuBrainAssetRef,
        pub fast_weights: GpuBrainAssetRef,
        pub eligibility: GpuBrainAssetRef,
        pub replay_journal: GpuBrainAssetRef,
        pub replay_journal_generation: u64,
        pub replay_journal_cursor: u32,
        pub replay_journal_event_count: u32,
        pub activation_state: GpuBrainAssetRef,
        pub neuron_homeostasis: GpuBrainAssetRef,
        pub checkpoint_tick: Tick,
        #[serde(default)]
        pub exact_cognitive_state: Option<GpuBrainAssetRef>,
        pub last_learning_replay_key: Option<OutcomeCreditReplayKey>,
        pub pending_eligibility: Option<PendingEligibilityCheckpoint>,
        pub pending_experience_transaction: Option<GpuBrainAssetRef>,
        pub memory: MemorySidecarSaveState,
        pub topology: TopologySidecarSaveSummary,
        pub tracked_objects: TrackedObjectRegistrySaveState,
        #[serde(default)]
        pub language_grounding: LanguageGroundingLedger,
        #[serde(default)]
        pub life_statistics: Option<PassiveLifeStatistics>,
        pub sleep: SleepState,
        pub sleep_assets: GpuSleepAssetState,
        pub backend_provenance: GpuBackendProvenanceSave,
        pub runtime_profile_id: u16,
        pub runtime_profile_digest: [u64; 4],
        pub activity_policy_version: u16,
        pub activity_policy_digest: [u64; 4],
        pub throttle_replay: ThrottleReplaySaveState,
    } => validate
}

impl GpuBrainSaveState {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        check_schema("alife.gpu_brain_save_state.v6", GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION, self.schema_version)?;
        let topology_asset =
            self.live_structural_topology.as_ref().ok_or(ContractError::InvalidSparseProjectionSchema)?;
        self.organism_id.validate()?;
        BrainCapacityClass::production_for_id(self.capacity_class_id)?;
        self.sensor_profile.validate_contract()?;
        self.memory.validate_for(self.organism_id, self.sensor_profile)?;
        self.topology.validate_for(self.organism_id, self.sensor_profile)?;
        self.tracked_objects.validate_contract()?;
        self.language_grounding.validate_contract()?;
        if let Some(stats) = &self.life_statistics {
            stats.validate_contract()?;
            bail_if!(stats.organism_id() != self.organism_id, ContractError::BrainOwnershipMismatch.into());
        }
        bail_if!(self.tracked_objects.organism_id != self.organism_id, ContractError::BrainOwnershipMismatch.into());
        check_cg(
            self.phenotype_hash != PhenotypeHash([0; 4])
                && self.active_weight_generation > 0
                && self.active_weight_bank <= 1
                && self.active_eligibility_bank <= 1
                && self.learning_transaction_generation > 0
                && self.replay_journal_generation > 0,
        )?;
        for asset in [
            &self.immutable_phenotype,
            &self.phenotype_compiler_inputs,
            &self.lifetime_weights,
            &self.fast_weights,
            &self.eligibility,
            &self.replay_journal,
            &self.activation_state,
            &self.neuron_homeostasis,
            topology_asset,
        ]
        .into_iter()
        .chain(&self.pending_experience_transaction)
        .chain(&self.exact_cognitive_state)
        {
            asset.validate()?;
        }
        self.sleep_assets.validate_refs()?;
        self.sleep.validate_contract()?;
        self.backend_provenance.validate()?;
        self.throttle_replay.validate()?;
        let activity_policy =
            BrainActivityPolicyV1::for_version_and_digest(self.activity_policy_version, self.activity_policy_digest)
                .map_err(|_| PersistenceError::Contract(ContractError::BrainActivitySequenceMismatch))?;
        let throttle_ok = self.throttle_replay.last_checkpoint.as_ref().is_none_or(|c| {
            c.organism_id_raw == self.organism_id.raw()
                && c.class_id_raw == self.capacity_class_id.raw()
                && c.tick <= self.checkpoint_tick.raw()
        });
        bail_if!(
            self.runtime_profile_id == 0
                || self.runtime_profile_digest == [0; 4]
                || self.activity_policy_version != activity_policy.policy_version
                || self.activity_policy_digest != activity_policy.policy_digest
                || self.throttle_replay.policy_version != self.activity_policy_version
                || self.throttle_replay.policy_digest != self.activity_policy_digest
                || !throttle_ok,
            ContractError::BrainActivitySequenceMismatch.into()
        );
        if let Some(last) = self.last_learning_replay_key {
            last.organism_id.validate()?;
            last.sequence_id.validate()?;
            if last.organism_id != self.organism_id || last.phenotype_hash != self.phenotype_hash {
                return Err(ContractError::LearningEvidenceMismatch.into());
            }
        }
        if let Some(pending) = self.pending_eligibility {
            pending.validate_contract()?;
        }
        match (
            self.pending_eligibility,
            self.pending_experience_transaction.as_ref(),
            self.memory.retained_learning.as_ref(),
        ) {
            (None, None, None) | (Some(_), Some(_), None) => {}
            (Some(pending), None, Some(recovery)) if recovery.pending == pending => {}
            _ => return Err(ContractError::LearningEvidenceMismatch.into()),
        }
        self.validate_sleep_transaction()
    }

    pub fn promoted_completed_sleep_state(&self) -> Result<Self, PersistenceError> {
        self.validate()?;
        let missing = || PersistenceError::Contract(ConsolidationGenerationMismatch);
        let ConsolidationState::Completed { request, staged } = self.sleep.consolidation else { return Err(missing()) };
        let mut promoted = self.clone();
        promoted.active_weight_generation = staged.output_generation;
        promoted.active_weight_bank = staged.output_weight_bank;
        promoted.active_eligibility_bank = staged.output_eligibility_bank;
        promoted.learning_transaction_generation =
            self.learning_transaction_generation.checked_add(1).ok_or_else(missing)?;
        promoted.lifetime_weights = self.sleep_assets.lifetime_staging.clone().ok_or_else(missing)?;
        promoted.fast_weights = self.sleep_assets.fast_staging.clone().ok_or_else(missing)?;
        promoted.eligibility = self.sleep_assets.eligibility_staging.clone().ok_or_else(missing)?;
        promoted.replay_journal = self.sleep_assets.replay_journal_staging.clone().ok_or_else(missing)?;
        promoted.replay_journal_generation = staged.replay_journal_generation;
        promoted.replay_journal_cursor = staged.replay_journal_cursor;
        promoted.replay_journal_event_count = staged.replay_journal_event_count;
        promoted.sleep.consolidation = ConsolidationState::Committed {
            cycle_id: request.cycle_id,
            output_generation: staged.output_generation,
            output_digest: staged.output_digest,
        };
        promoted.sleep_assets = GpuSleepAssetState::default();
        promoted.validate()?;
        Ok(promoted)
    }

    pub fn asset_references(&self) -> Vec<&GpuBrainAssetRef> {
        let mut refs = vec![
            &self.immutable_phenotype,
            &self.phenotype_compiler_inputs,
            &self.lifetime_weights,
            &self.fast_weights,
            &self.eligibility,
            &self.replay_journal,
            &self.activation_state,
            &self.neuron_homeostasis,
            &self.memory.compaction.active_bank_asset,
            &self.topology.summary_asset,
            &self.throttle_replay.sequence_asset,
        ];
        refs.extend(
            [
                &self.pending_experience_transaction,
                &self.exact_cognitive_state,
                &self.live_structural_topology,
                &self.memory.compaction.staged_bank_asset,
                &self.sleep_assets.replay_batch,
                &self.sleep_assets.lifetime_staging,
                &self.sleep_assets.fast_staging,
                &self.sleep_assets.eligibility_staging,
                &self.sleep_assets.replay_journal_staging,
            ]
            .into_iter()
            .filter_map(Option::as_ref),
        );
        if let Some(r) = &self.memory.retained_learning {
            refs.push(&r.sealed_patch_asset);
            refs.push(&r.neural_receptor_frame_asset);
        }
        refs
    }

    pub fn validate_asset_manifest(&self, manifest: &AssetManifest) -> Result<(), PersistenceError> {
        self.validate()?;
        for asset in self.asset_references() {
            let mut matches = manifest.entries.iter().filter(|e| e.asset_id == asset.asset_id);
            let entry = matches
                .next()
                .ok_or_else(|| PersistenceError::MissingAssetReference { asset_id: asset.asset_id.clone() })?;
            if matches.next().is_some() {
                return Err(PersistenceError::InvalidAssetManifest {
                    asset_id: asset.asset_id.clone(),
                    message: "duplicate GPU checkpoint asset reference",
                });
            }
            if entry.digest != asset.digest {
                return Err(PersistenceError::DigestMismatch {
                    asset_id: asset.asset_id.clone(),
                    expected: asset.digest.0.clone(),
                    actual: entry.digest.0.clone(),
                });
            }
        }
        Ok(())
    }

    fn validate_sleep_transaction(&self) -> Result<(), PersistenceError> {
        let ok = match self.sleep.consolidation {
            ConsolidationState::None => {
                self.sleep_assets.replay_batch.is_none() && !self.sleep_assets.has_any_staging()
            }
            ConsolidationState::Pending { .. } => {
                self.sleep_assets.replay_batch.is_some() && !self.sleep_assets.has_any_staging()
            }
            ConsolidationState::Prepared { request } | ConsolidationState::Submitted { request, .. } => {
                self.sleep_assets.replay_batch.is_some()
                    && !self.sleep_assets.has_any_staging()
                    && request.phenotype_hash == self.phenotype_hash
                    && request.input_generation == self.active_weight_generation
            }
            ConsolidationState::Completed { request, staged } => {
                self.sleep_assets.replay_batch.is_some()
                    && self.sleep_assets.has_all_staging()
                    && request.phenotype_hash == self.phenotype_hash
                    && request.input_generation == self.active_weight_generation
                    && staged.output_generation == request.expected_output_generation
            }
            ConsolidationState::Committed { output_generation, .. } => {
                self.sleep_assets.replay_batch.is_none()
                    && !self.sleep_assets.has_any_staging()
                    && output_generation == self.active_weight_generation
            }
        };
        check_cg(ok).map_err(PersistenceError::Contract)
    }
}

fn checked_count(value: u32) -> ContractResult<usize> {
    check_cg(value != 0)?;
    checked_count_allow_zero(value)
}
fn checked_count_allow_zero(value: u32) -> ContractResult<usize> {
    usize::try_from(value).map_err(|_| ConsolidationGenerationMismatch)
}
fn write_float_bits(digest: &mut CanonicalDigestBuilder, bits: &[u32]) -> ContractResult<()> {
    bail_if!(bits.iter().any(|&b| b == 0x8000_0000 || !f32::from_bits(b).is_finite()), ContractError::NonFiniteFloat);
    digest.write_u32_seq(bits);
    Ok(())
}
fn validate_replay_event(event: &SleepReplayEvent) -> ContractResult<()> {
    event.sequence_id.validate()?;
    event.action_id.validate()?;
    check_cg(
        event.frame_digest != PerceptionFrameDigest([0; 4])
            && event.candidate_feature_digest != CandidateFeatureDigest([0; 2])
            && event.modulator.lanes().iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)),
    )
}
fn write_replay_event(digest: &mut CanonicalDigestBuilder, event: &SleepReplayEvent) -> ContractResult<()> {
    validate_replay_event(event)?;
    digest.write_u64s(&[event.sequence_id.raw(), event.originating_tick.raw()]);
    digest.write_u64s(&event.frame_digest.0);
    digest.write_u64s(&event.candidate_feature_digest.0);
    digest.write_u32(event.action_id.raw());
    digest.write_u8(event.family.raw());
    digest.write_f32s(event.modulator.lanes())
}
