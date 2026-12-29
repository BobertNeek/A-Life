//! Exact portable checkpoint construction and validated GPU restore.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use alife_core::{
    BoundedReplayBatch, BrainActivityPolicyV1, BrainCapacityClass, BrainPhenotype, ConsolidationState, ExperiencePatch,
    ExperiencePatchBuilder, FoundationWeightApplication, FoundationWeightAsset, LanguageGroundingLedger,
    LegacyNano512CompatibilityReceipt, MemorySidecarState, NeuralReceptorFrame, OrganismId, PassiveLifeStatistics,
    PhenotypeCompiler, PhenotypeCompilerInputs, PhenotypeHash, PortableMemoryBankAssetV2,
    PortableTopologySidecarAssetV1, ScaffoldContractError, SensorProfileIdentity, SensoryAbiVersion, SleepState, Tick,
    TopologySidecar, Validate,
};
use alife_gpu_backend::{
    decode_exact_population_capture_row, decode_exact_population_completed_sleep_staging,
    decode_exact_population_sleep_replay, GpuActivityRestoreInput, GpuActivityRuntimeSnapshot,
    GpuBrainBatchRestoreItem, GpuBrainCheckpointParts, GpuBrainCheckpointSnapshot, GpuBrainHandle,
    GpuBrainRestoreReceipt, GpuBrainRestoreRequest, GpuClosedLoopBackend, GpuCompactCheckpointAuthorityV1,
    GpuCompletedSleepStagingInputParts, GpuCompletedSleepStagingParts, GpuExactPopulationCaptureRowV1,
    GpuLiveTopologyCheckpointV1, GpuPortableActivityRestoreRecord, GpuReplayEventRecord, GpuReplaySynapseSpanRecord,
    GpuRuntimeProfile, GpuV11Checkpoint, PendingEligibilityRestoreParts, GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
};
use alife_world::persistence::{
    AssetManifest, AssetManifestEntry, DurableFounderCognitiveState, ExactCognitiveCheckpointState,
    GpuBackendProvenanceSave, GpuBrainAssetRef, GpuBrainSaveState, GpuSleepAssetState, MemorySidecarSaveState,
    NeuralGpuBackendApi, PendingEligibilityCheckpoint, PortableActivationBanksV1, PortableDualWeightBankV1,
    PortableEligibilityBanksV1, PortableNeuronHomeostasisV1, PortableReplayJournalV1, PortableThrottleCheckpoint,
    RetainedLearningRecoverySaveState, ThrottleReplaySaveInput, ThrottleReplaySaveState, TopologySidecarSaveSummary,
    GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION, GPU_BRAIN_HOMEOSTASIS_LANES_PER_NEURON,
    GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION, GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION,
    GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION, GPU_BRAIN_WEIGHT_LAYER_FAST, GPU_BRAIN_WEIGHT_LAYER_LIFETIME,
    THROTTLE_REPLAY_SAVE_SCHEMA_VERSION,
};
use alife_world::{
    initial_tracked_object_id, TrackedObjectRegistrySaveState, TRACKED_OBJECT_REGISTRY_SAVE_SCHEMA_VERSION,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::{GameAppShellError, GpuAuthoritativeSession, GpuSessionFailStopCause};

use super::{
    content_store::GpuCheckpointAssetStore,
    phenotype_cache::{serialized_json_equals, Source},
    replay_codec::{decode_physical_replay, encode_portable_replay},
};

const PENDING_TRANSACTION_SCHEMA_VERSION: u16 = 1;
const RUNTIME_REPLAY_STATE_SCHEMA_VERSION: u16 = 1;

macro_rules! fail_if {
    ($cond:expr, $err:expr) => {
        if $cond {
            return Err(($err).into());
        }
    };
}

macro_rules! seal_asset {
    ($expr:expr) => {{
        let mut a = $expr;
        a.canonical_digest = a.recompute_canonical_digest()?;
        a.validate()?;
        a
    }};
}

fn validate_nano512_foundation_authority(
    phenotype: &BrainPhenotype,
    compiler_inputs: &PhenotypeCompilerInputs,
    exact_receipt: Option<&LegacyNano512CompatibilityReceipt>,
) -> Result<(), ScaffoldContractError> {
    match (
        phenotype.legacy_foundation_compatibility_abi(),
        compiler_inputs.foundation_weight_application(),
        exact_receipt,
    ) {
        (None, None, None) => Ok(()),
        (Some(_), None, Some(receipt)) => {
            receipt.validate_against(phenotype, &FoundationWeightAsset::builtin_nano512_v1(phenotype.sensor_profile())?)
        }
        (Some(_), Some(FoundationWeightApplication::Nano512FounderOverlayV1 { .. }), None) => {
            FoundationWeightAsset::builtin_nano512_v1(phenotype.sensor_profile())?.validate_against(phenotype)
        }
        _ => Err(ScaffoldContractError::PhenotypeCompile),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PortableRuntimeReplayStateV1 {
    schema_version: u16,
    journal: PortableReplayJournalV1,
    replay_patches: Vec<ExperiencePatch>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PortableRuntimeReplayStateWire {
    Runtime(PortableRuntimeReplayStateV1),
    Legacy(PortableReplayJournalV1),
}

pub fn current_backend_provenance(
    backend: &GpuClosedLoopBackend,
    capacity: &BrainCapacityClass,
) -> Result<GpuBackendProvenanceSave, GameAppShellError> {
    backend_provenance_from_receipt_and_budget(backend.hardware_receipt(), backend.runtime_budget(), capacity)
}

pub fn backend_provenance_from_receipt_and_budget(
    hardware: &alife_gpu_backend::GpuHardwareReceipt,
    budget: &alife_gpu_backend::GpuRuntimeBudget,
    capacity: &BrainCapacityClass,
) -> Result<GpuBackendProvenanceSave, GameAppShellError> {
    let api = NeuralGpuBackendApi::try_from_slug(&hardware.backend_api)?;
    let mut parts = hardware.backend_version.split('.');
    let mut next_u16 =
        || parts.next().and_then(|v| v.parse::<u16>().ok()).ok_or(ScaffoldContractError::NeuralBackendUnavailable);
    let (major, minor, patch) = (next_u16()?, next_u16()?, next_u16()?);
    fail_if!(parts.next().is_some(), ScaffoldContractError::NeuralBackendUnavailable);
    let mut provenance = GpuBackendProvenanceSave {
        schema_version: GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION,
        backend_api_raw: api.raw(),
        vendor_id: hardware.vendor_id,
        device_id: hardware.device_id,
        backend_version_major: major,
        backend_version_minor: minor,
        backend_version_patch: patch,
        adapter_name_len: 0,
        adapter_name_utf8: [0; 128],
        driver_digest: hardware.driver_digest,
        required_features_digest: budget.required_features_digest()?,
        required_limits_digest: budget.required_limits_digest_for(capacity.execution())?,
        available_features_digest: hardware.feature_digest,
        adapter_limits_digest: hardware.limits_digest,
    };
    provenance.set_adapter_name(&hardware.adapter_name)?;
    Ok(provenance)
}

fn portable_activity_checkpoint_from_snapshot(
    snapshot: &GpuActivityRuntimeSnapshot,
) -> Result<Vec<PortableThrottleCheckpoint>, GameAppShellError> {
    match (snapshot.pressure, snapshot.throttle.as_ref(), snapshot.work.as_ref()) {
        (Some(p), Some(t), Some(w)) => {
            fail_if!(
                snapshot.next_sequence_cursor != p.sequence_cursor.checked_add(1).unwrap_or(0),
                ScaffoldContractError::BrainActivitySequenceMismatch
            );
            Ok(vec![PortableThrottleCheckpoint {
                schema_version: alife_world::persistence::PORTABLE_THROTTLE_CHECKPOINT_SCHEMA_VERSION,
                policy_version: t.policy_version,
                organism_id_raw: p.organism_id_raw,
                tick: p.tick,
                class_id_raw: p.class_id_raw,
                sequence_cursor: p.sequence_cursor,
                dispatch_generation: p.dispatch_generation,
                frame_digest: p.frame_digest,
                source_dispatch_generation: p.source_dispatch_generation,
                source_frame_digest: p.source_frame_digest,
                completed_gpu_time_ns: p.completed_gpu_time_ns,
                queue_depth: p.queue_depth,
                logical_heap_pressure_q16: p.logical_heap_pressure_q16,
                brain_atp_fraction_q16: p.brain_atp_fraction_q16,
                level: t.level,
                microsteps: t.microsteps,
                enabled_route_ids: t.enabled_route_ids.clone(),
                route_schedule_digest: t.route_schedule_digest,
                work: w.counters,
                neural_cost_q24: w.neural_cost_q24,
                atp_before_q16: w.atp_before_q16,
                atp_debit_q16: w.atp_debit_q16,
                atp_after_q16: w.atp_after_q16,
                policy_digest: t.policy_digest,
                portable_digest: [0; 4],
            }
            .seal()?])
        }
        (None, None, None) if snapshot.next_sequence_cursor == 1 => Ok(Vec::new()),
        _ => Err(ScaffoldContractError::BrainActivitySequenceMismatch.into()),
    }
}

fn portable_activity_restore_input(s: &GpuBrainSaveState) -> GpuActivityRestoreInput {
    GpuActivityRestoreInput {
        next_sequence_cursor: s.throttle_replay.next_sequence_cursor,
        checkpoint_tick: s.checkpoint_tick.raw(),
        next_completed_gpu_time_ns: s.throttle_replay.next_completed_gpu_time_ns,
        brain_atp_q16: s.throttle_replay.brain_atp_q16,
        last_world_atp_tick: s.throttle_replay.last_world_atp_tick,
        record: s.throttle_replay.last_checkpoint.as_ref().map(|c| GpuPortableActivityRestoreRecord {
            policy_version: c.policy_version,
            organism_id_raw: c.organism_id_raw,
            tick: c.tick,
            class_id_raw: c.class_id_raw,
            sequence_cursor: c.sequence_cursor,
            dispatch_generation: c.dispatch_generation,
            frame_digest: c.frame_digest,
            source_dispatch_generation: c.source_dispatch_generation,
            source_frame_digest: c.source_frame_digest,
            completed_gpu_time_ns: c.completed_gpu_time_ns,
            queue_depth: c.queue_depth,
            logical_heap_pressure_q16: c.logical_heap_pressure_q16,
            brain_atp_fraction_q16: c.brain_atp_fraction_q16,
            level: c.level,
            microsteps: c.microsteps,
            enabled_route_ids: c.enabled_route_ids.clone(),
            route_schedule_digest: c.route_schedule_digest,
            work: c.work,
            neural_cost_q24: c.neural_cost_q24,
            atp_before_q16: c.atp_before_q16,
            atp_debit_q16: c.atp_debit_q16,
            atp_after_q16: c.atp_after_q16,
            policy_digest: c.policy_digest,
        }),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuBrainCheckpointWrite {
    pub save_state: GpuBrainSaveState,
    pub manifest_entries: Vec<AssetManifestEntry>,
    pub checkpoint_digest: [u64; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuDurableFounderWrite {
    pub checkpoint: GpuBrainCheckpointWrite,
    pub phenotype: BrainPhenotype,
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub next_experience_sequence_raw: u64,
    pub durable_cognitive_state: Option<GpuBrainAssetRef>,
}

#[derive(Debug)]
pub struct RestoredGpuBrainCheckpoint {
    pub receipt: GpuBrainRestoreReceipt,
    pub phenotype: BrainPhenotype,
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub legacy_nano512_compatibility_receipt: Option<LegacyNano512CompatibilityReceipt>,
    pub sleep: SleepState,
    pub pending_transaction: Option<ExperiencePatchBuilder>,
    pub memory: MemorySidecarState,
    pub topology: TopologySidecar,
    pub tracked_objects: TrackedObjectRegistrySaveState,
    pub language_grounding: LanguageGroundingLedger,
    pub life_statistics: Option<PassiveLifeStatistics>,
    pub retained_learning: Option<RestoredRetainedLearning>,
    pub exact_cognitive_state: Option<ExactCognitiveCheckpointState>,
    pub replay_patches: Vec<ExperiencePatch>,
}

pub struct GpuBrainSidecarCapture<'a> {
    pub sensor_profile: SensorProfileIdentity,
    pub memory: &'a MemorySidecarState,
    pub topology: &'a TopologySidecar,
    pub tracked_objects: TrackedObjectRegistrySaveState,
    pub language_grounding: &'a LanguageGroundingLedger,
    pub life_statistics: &'a PassiveLifeStatistics,
    pub legacy_nano512_compatibility_receipt: Option<&'a LegacyNano512CompatibilityReceipt>,
    pub retained_learning: Option<RetainedLearningCapture<'a>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuExactCheckpointTransactionContextV1 {
    pub capacity_class_id: alife_core::BrainClassId,
    pub backend_provenance: GpuBackendProvenanceSave,
    pub runtime_profile: GpuRuntimeProfile,
    pub activity_policy: BrainActivityPolicyV1,
}

impl GpuExactCheckpointTransactionContextV1 {
    pub fn capture(backend: &GpuClosedLoopBackend, capacity: &BrainCapacityClass) -> Result<Self, GameAppShellError> {
        let runtime_profile = *backend.runtime_profile();
        runtime_profile.validate_contract()?;
        let activity_policy = *backend.activity_policy();
        activity_policy.validate_contract()?;
        Ok(Self {
            capacity_class_id: capacity.id(),
            backend_provenance: current_backend_provenance(backend, capacity)?,
            runtime_profile,
            activity_policy,
        })
    }

    fn validate_for(&self, capacity: &BrainCapacityClass) -> Result<(), GameAppShellError> {
        fail_if!(self.capacity_class_id != capacity.id(), ScaffoldContractError::BrainOwnershipMismatch);
        self.runtime_profile.validate_contract()?;
        self.activity_policy.validate_contract()?;
        self.backend_provenance.validate()?;
        Ok(())
    }
}

pub struct RetainedLearningCapture<'a> {
    pub sealed_patch: &'a ExperiencePatch,
    pub neural_receptors: &'a NeuralReceptorFrame,
    pub attempts: u8,
    pub last_error_code: &'static str,
}

#[derive(Debug)]
pub struct RestoredRetainedLearning {
    pub sealed_patch: ExperiencePatch,
    pub neural_receptors: NeuralReceptorFrame,
    pub attempts: u8,
    pub last_error_code: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PhysicalReplayParts {
    pub events: Vec<GpuReplayEventRecord>,
    pub spans: Vec<GpuReplaySynapseSpanRecord>,
    pub samples: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PendingExperienceTransactionV1 {
    schema_version: u16,
    builder: ExperiencePatchBuilder,
}

impl GpuBrainCheckpointWrite {
    pub fn attach_exact_cognitive_state(
        &mut self,
        store: &GpuCheckpointAssetStore,
        state: &ExactCognitiveCheckpointState,
    ) -> Result<(), GameAppShellError> {
        state.validate()?;
        fail_if!(
            state.organism_id != self.save_state.organism_id
                || state.checkpoint_tick != self.save_state.checkpoint_tick,
            ScaffoldContractError::BrainOwnershipMismatch
        );
        self.save_state.exact_cognitive_state =
            Some(store.put_json("v11-exact-cognitive", state, &mut self.manifest_entries)?);
        Ok(())
    }

    pub fn attach_durable_founder_state(
        &mut self,
        store: &GpuCheckpointAssetStore,
        state: &DurableFounderCognitiveState,
    ) -> Result<GpuBrainAssetRef, GameAppShellError> {
        state.validate()?;
        store.put_json("v11-durable-founder-cognitive", state, &mut self.manifest_entries)
    }
}

/// An immutable pairing of one asset store and one fully checked manifest.
/// Each asset read still checks the bytes it decodes. A later restore starts
/// a new session and checks the complete manifest again.
pub struct GpuCheckpointRestore<'a> {
    store: &'a GpuCheckpointAssetStore,
    manifest: &'a AssetManifest,
}

/// CPU-verified restore payload ready for sequential GPU installation.
pub struct PreparedExactBrainRestore {
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    checkpoint_tick: Tick,
    state_digest: [u64; 4],
    provenance: GpuBackendProvenanceSave,
    runtime_profile: GpuRuntimeProfile,
    activity_policy: BrainActivityPolicyV1,
    store_root: std::path::PathBuf,
    closure: PortableRestoreClosure,
}

impl PreparedExactBrainRestore {
    pub fn phenotype(&self) -> &BrainPhenotype {
        &self.closure.phenotype
    }

    pub fn compiler_inputs(&self) -> &PhenotypeCompilerInputs {
        &self.closure.compiler_inputs
    }

    pub fn exact_cognitive_state(&self) -> Option<&ExactCognitiveCheckpointState> {
        self.closure.exact_cognitive_state.as_ref()
    }

    pub fn live_topology_v11(&self) -> Option<&GpuV11Checkpoint> {
        self.closure.live_topology.as_ref().map(|topology| &topology.v11_checkpoint)
    }

    pub fn memory_latest_durable_sequence_raw(&self) -> u64 {
        self.closure.memory.latest_durable_sequence_raw()
    }

    pub fn has_retained_learning(&self) -> bool {
        self.closure.retained_learning.is_some()
    }
}

impl std::fmt::Debug for PreparedExactBrainRestore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedExactBrainRestore")
            .field("organism_id", &self.organism_id)
            .field("phenotype_hash", &self.phenotype_hash)
            .field("checkpoint_tick", &self.checkpoint_tick)
            .finish_non_exhaustive()
    }
}

struct PortableRestoreClosure {
    exact_cognitive_state: Option<ExactCognitiveCheckpointState>,
    phenotype: BrainPhenotype,
    compiler_inputs: PhenotypeCompilerInputs,
    memory: MemorySidecarState,
    topology: TopologySidecar,
    retained_learning: Option<RestoredRetainedLearning>,
    replay_patches: Vec<ExperiencePatch>,
    live_topology: Option<GpuLiveTopologyCheckpointV1>,
    live_total_synapse_count: u32,
    live_recurrent_synapse_count: u32,
    live_decoder_synapse_count: u32,
    checkpoint: GpuBrainCheckpointSnapshot,
}

#[cfg(feature = "hot-weight-workbench")]
pub struct WorkbenchPortableRestoreClosure {
    pub exact: ExactCognitiveCheckpointState,
    pub phenotype: BrainPhenotype,
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub next_durable_sequence: u64,
}

struct BankEncodeInput {
    weight_gen: u64,
    weight_bank: u8,
    elig_active_gen: u64,
    elig_inactive_gen: u64,
    elig_bank: u8,
    replay_gen: u64,
    replay_cursor: u32,
    replay_count: u32,
    lifetime_0: Vec<u32>,
    lifetime_1: Vec<u32>,
    fast_0: Vec<u32>,
    fast_1: Vec<u32>,
    rec_elig_0: Vec<u32>,
    rec_elig_1: Vec<u32>,
    dec_elig_0: Vec<u32>,
    dec_elig_1: Vec<u32>,
    replay: PhysicalReplayParts,
}

fn encode_bank_assets(
    phenotype: &BrainPhenotype,
    topo: &GpuLiveTopologyCheckpointV1,
    i: BankEncodeInput,
) -> Result<
    (PortableDualWeightBankV1, PortableDualWeightBankV1, PortableEligibilityBanksV1, PortableReplayJournalV1),
    ScaffoldContractError,
> {
    let p_hash = phenotype.phenotype_hash();
    let lifetime = seal_asset!(PortableDualWeightBankV1 {
        schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
        layer_raw: GPU_BRAIN_WEIGHT_LAYER_LIFETIME,
        phenotype_hash: p_hash,
        synapse_count: topo.total_synapse_count,
        active_generation: i.weight_gen,
        active_bank: i.weight_bank,
        bank_0_bits: i.lifetime_0,
        bank_1_bits: i.lifetime_1,
        canonical_digest: [0; 4],
    });
    let fast = seal_asset!(PortableDualWeightBankV1 {
        schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
        layer_raw: GPU_BRAIN_WEIGHT_LAYER_FAST,
        phenotype_hash: p_hash,
        synapse_count: topo.total_synapse_count,
        active_generation: i.weight_gen,
        active_bank: i.weight_bank,
        bank_0_bits: i.fast_0,
        bank_1_bits: i.fast_1,
        canonical_digest: [0; 4],
    });
    let eligibility = seal_asset!(PortableEligibilityBanksV1 {
        schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
        phenotype_hash: p_hash,
        recurrent_count: topo.recurrent_synapse_count,
        decoder_count: topo.decoder_synapse_count,
        active_generation: i.elig_active_gen,
        inactive_generation: i.elig_inactive_gen,
        active_bank: i.elig_bank,
        recurrent_bank_0_bits: i.rec_elig_0,
        recurrent_bank_1_bits: i.rec_elig_1,
        decoder_bank_0_bits: i.dec_elig_0,
        decoder_bank_1_bits: i.dec_elig_1,
        canonical_digest: [0; 4],
    });
    let journal = encode_portable_replay(
        p_hash,
        phenotype.replay_capture_plan().canonical_digest(),
        i.replay_gen,
        i.replay_cursor,
        i.replay_count,
        &i.replay,
    )?;
    Ok((lifetime, fast, eligibility, journal))
}

fn snapshot_and_remove(
    backend: &mut GpuAuthoritativeSession,
    handle: GpuBrainHandle,
    tick: Tick,
) -> Result<GpuBrainCheckpointSnapshot, GameAppShellError> {
    let snap = match backend.snapshot_brain(handle, tick) {
        Ok(s) => s,
        Err(e) => {
            let _ = backend.remove_brain(handle);
            return Err(e.into());
        }
    };
    backend.remove_brain(handle)?;
    Ok(snap)
}

impl GpuCheckpointAssetStore {
    fn put_json<T: Serialize>(
        &self,
        kind: &'static str,
        value: &T,
        entries: &mut Vec<AssetManifestEntry>,
    ) -> Result<GpuBrainAssetRef, GameAppShellError> {
        let (asset, entry) = self.write_json(kind, value)?;
        entries.push(entry);
        Ok(asset)
    }

    fn read_val<T: DeserializeOwned>(
        &self,
        manifest: &AssetManifest,
        asset: &GpuBrainAssetRef,
    ) -> Result<T, GameAppShellError> {
        Ok(self.read_json(manifest, asset)?.0)
    }

    fn read_runtime_replay(
        &self,
        manifest: &AssetManifest,
        asset: &GpuBrainAssetRef,
        organism_id: OrganismId,
    ) -> Result<(PortableReplayJournalV1, Vec<ExperiencePatch>), GameAppShellError> {
        match self.read_val::<PortableRuntimeReplayStateWire>(manifest, asset)? {
            PortableRuntimeReplayStateWire::Runtime(s) => {
                validate_runtime_replay_state(organism_id, &s)?;
                Ok((s.journal, s.replay_patches))
            }
            PortableRuntimeReplayStateWire::Legacy(r) if r.event_count == 0 => Ok((r, Vec::new())),
            PortableRuntimeReplayStateWire::Legacy(_) => Err(ScaffoldContractError::MissingPhaseData.into()),
        }
    }

    pub fn validate_compact_neural_reuse(
        &self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        source: &GpuBrainSaveState,
        handle: GpuBrainHandle,
        phenotype: &BrainPhenotype,
    ) -> Result<(), GameAppShellError> {
        let compact = backend.compact_checkpoint_authority(handle)?;
        backend.validate_compact_checkpoint_authority(handle, &compact)?;
        let activity = backend.snapshot_activity_state(handle)?;
        self.validate_compact_neural_reuse_evidence(
            manifest,
            source,
            handle.organism_id(),
            phenotype,
            &compact,
            &activity,
        )
    }

    pub fn validate_compact_neural_reuse_evidence(
        &self,
        manifest: &AssetManifest,
        source: &GpuBrainSaveState,
        organism_id: OrganismId,
        phenotype: &BrainPhenotype,
        compact: &GpuCompactCheckpointAuthorityV1,
        activity: &GpuActivityRuntimeSnapshot,
    ) -> Result<(), GameAppShellError> {
        manifest.validate_with_root(self.root())?;
        source.validate_asset_manifest(manifest)?;
        fail_if!(
            source.schema_version != GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION
                || source.organism_id != organism_id
                || source.phenotype_hash != phenotype.phenotype_hash()
                || source.capacity_class_id != phenotype.brain_class_id(),
            ScaffoldContractError::BrainOwnershipMismatch
        );
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        let topo_ref =
            source.live_structural_topology.as_ref().ok_or(ScaffoldContractError::InvalidSparseProjectionSchema)?;
        let live_topology: GpuLiveTopologyCheckpointV1 = self.read_val(manifest, topo_ref)?;
        live_topology.validate_for_capacity(&capacity)?;
        let eligibility: PortableEligibilityBanksV1 = self.read_val(manifest, &source.eligibility)?;
        eligibility.validate()?;
        let activation: PortableActivationBanksV1 = self.read_val(manifest, &source.activation_state)?;
        activation.validate()?;
        let (replay, _) = self.read_runtime_replay(manifest, &source.replay_journal, source.organism_id)?;
        replay.validate()?;
        let expected = GpuCompactCheckpointAuthorityV1::try_new(
            activation.active_side,
            activation.logical_dispatch_generation,
            source.active_weight_generation,
            source.active_weight_bank,
            eligibility.active_generation,
            eligibility.inactive_generation,
            source.active_eligibility_bank,
            replay.generation,
            replay.cursor,
            replay.event_count,
            source.learning_transaction_generation,
            source.last_learning_replay_key,
            source.pending_eligibility.map(pending_restore_parts).transpose()?,
            live_topology.v11_checkpoint,
        )?;
        fail_if!(!compact.matches_published_cut(expected), ScaffoldContractError::ConsolidationGenerationMismatch);
        let throttle_seq = portable_activity_checkpoint_from_snapshot(activity)?;
        let saved_seq: Vec<PortableThrottleCheckpoint> =
            self.read_val(manifest, &source.throttle_replay.sequence_asset)?;
        fail_if!(
            saved_seq != throttle_seq
                || source.throttle_replay.next_sequence_cursor != activity.next_sequence_cursor
                || source.throttle_replay.next_completed_gpu_time_ns != activity.next_completed_gpu_time_ns
                || source.throttle_replay.last_checkpoint.as_ref() != throttle_seq.last(),
            ScaffoldContractError::BrainActivitySequenceMismatch
        );
        Ok(())
    }

    pub fn restore_brain_checkpoint(
        &self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        checkpoint: &GpuBrainCheckpointWrite,
    ) -> Result<RestoredGpuBrainCheckpoint, GameAppShellError> {
        fail_if!(checkpoint.save_state.exact_cognitive_state.is_none(), ScaffoldContractError::MissingPhaseData);
        self.restore_brain(backend, manifest, &checkpoint.save_state)
    }

    pub fn read_exact_cognitive_state(
        &self,
        manifest: &AssetManifest,
        asset: &GpuBrainAssetRef,
    ) -> Result<ExactCognitiveCheckpointState, GameAppShellError> {
        let candidate: ExactCognitiveCheckpointState = self.read_val(manifest, asset)?;
        candidate.validate()?;
        Ok(candidate)
    }

    pub fn read_durable_founder_state(
        &self,
        manifest: &AssetManifest,
        asset: &GpuBrainAssetRef,
    ) -> Result<DurableFounderCognitiveState, GameAppShellError> {
        let candidate: DurableFounderCognitiveState = self.read_val(manifest, asset)?;
        candidate.validate()?;
        Ok(candidate)
    }

    /// Return the committed bank only, after checking its exact checkpoint
    /// binding. This is also used to compare a promoted newborn with its donor.
    pub fn active_lifetime_bits(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
    ) -> Result<Vec<u32>, GameAppShellError> {
        self.active_bank_bits(manifest, brain, true)
    }

    /// For before/after evidence. Never a fallback for a missing lifetime bank.
    pub fn active_fast_bits(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
    ) -> Result<Vec<u32>, GameAppShellError> {
        self.active_bank_bits(manifest, brain, false)
    }

    fn active_bank_bits(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
        lifetime: bool,
    ) -> Result<Vec<u32>, GameAppShellError> {
        let (reference, layer) = if lifetime {
            (&brain.lifetime_weights, GPU_BRAIN_WEIGHT_LAYER_LIFETIME)
        } else {
            (&brain.fast_weights, GPU_BRAIN_WEIGHT_LAYER_FAST)
        };
        let bank: PortableDualWeightBankV1 = self.read_val(manifest, reference)?;
        bank.validate()?;
        fail_if!(
            bank.layer_raw != layer
                || bank.active_bank != brain.active_weight_bank
                || bank.active_generation != brain.active_weight_generation
                || bank.phenotype_hash != brain.phenotype_hash,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        Ok(if bank.active_bank == 0 { bank.bank_0_bits } else { bank.bank_1_bits })
    }

    /// Compare learned circuitry by its actual synapse addresses and retained
    /// V11 state. Discard only scratch data and unaccepted structural edits.
    pub fn promoted_topology(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
    ) -> Result<GpuLiveTopologyCheckpointV1, GameAppShellError> {
        let reference = brain.live_structural_topology.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let mut graph: GpuLiveTopologyCheckpointV1 = self.read_val(manifest, reference)?;
        graph.validate_for_capacity(&BrainCapacityClass::production_for_id(brain.capacity_class_id)?)?;
        fail_if!(graph.phenotype_hash != brain.phenotype_hash, ScaffoldContractError::PhenotypeCompile);
        let state = &mut graph.v11_checkpoint;
        state.structural = state.structural.for_promoted_founder();
        state.work = Default::default();
        state.vnext_kv_scratchpad.fill(0.);
        Ok(graph)
    }

    /// Check the *recorded* newborn banks, including the inactive copies.
    /// A valid ExactResume checkpoint can contain nonzero traces in any of
    /// these buffers, so ordinary checkpoint integrity alone is insufficient.
    pub fn validate_promoted_banks(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
        learned: &DurableFounderCognitiveState,
    ) -> Result<(), GameAppShellError> {
        let reference = brain.live_structural_topology.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let graph: GpuLiveTopologyCheckpointV1 = self.read_val(manifest, reference)?;
        graph.validate_for_capacity(&BrainCapacityClass::production_for_id(brain.capacity_class_id)?)?;
        let state = &graph.v11_checkpoint;
        let lifetime: PortableDualWeightBankV1 = self.read_val(manifest, &brain.lifetime_weights)?;
        let fast: PortableDualWeightBankV1 = self.read_val(manifest, &brain.fast_weights)?;
        let eligibility: PortableEligibilityBanksV1 = self.read_val(manifest, &brain.eligibility)?;
        let activations: PortableActivationBanksV1 = self.read_val(manifest, &brain.activation_state)?;
        lifetime.validate()?;
        fast.validate()?;
        eligibility.validate()?;
        activations.validate()?;
        let transient = [
            &fast.bank_0_bits,
            &fast.bank_1_bits,
            &eligibility.recurrent_bank_0_bits,
            &eligibility.recurrent_bank_1_bits,
            &eligibility.decoder_bank_0_bits,
            &eligibility.decoder_bank_1_bits,
            &activations.activation_a_bits,
            &activations.activation_b_bits,
        ];
        fail_if!(
            graph.phenotype_hash != brain.phenotype_hash
                || state.dendritic_branches != learned.dendritic_branches
                || state.structural != learned.structural_plasticity
                || state.structural != state.structural.for_promoted_founder()
                || state.work != Default::default()
                || state.vnext_kv_scratchpad.iter().any(|&v| v != 0.)
                || lifetime.bank_0_bits != lifetime.bank_1_bits
                || lifetime.synapse_count != graph.total_synapse_count
                || transient.iter().any(|bank| bank.iter().any(|&v| v != 0)),
            ScaffoldContractError::LearningEvidenceMismatch
        );
        Ok(())
    }

    pub fn clone_durable_founder(
        &self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        source_state: &GpuBrainSaveState,
        target_organism_id: OrganismId,
        target_world_seed: u64,
        target_tick: Tick,
    ) -> Result<GpuDurableFounderWrite, GameAppShellError> {
        self.clone_durable_founder_into(
            self,
            backend,
            manifest,
            source_state,
            target_organism_id,
            target_world_seed,
            target_tick,
        )
    }

    /// Read the learned parent from this store and write all newborn assets
    /// directly into the destination. The source catalog may be read-only.
    #[allow(clippy::too_many_arguments)]
    pub fn clone_durable_founder_into(
        &self,
        destination: &Self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        source_state: &GpuBrainSaveState,
        target_organism_id: OrganismId,
        target_world_seed: u64,
        target_tick: Tick,
    ) -> Result<GpuDurableFounderWrite, GameAppShellError> {
        self.clone_founder_into(
            destination,
            backend,
            manifest,
            source_state,
            target_organism_id,
            target_world_seed,
            target_tick,
            false,
        )
    }

    /// Breed promotion retains learned circuitry, but deliberately starts
    /// empty autobiographical stores. Archive mind clones have a different
    /// contract and still retain their rebound episodic memory.
    #[allow(clippy::too_many_arguments)]
    pub fn promote_breed_into(
        &self,
        destination: &Self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        source_state: &GpuBrainSaveState,
        target_organism_id: OrganismId,
        target_world_seed: u64,
        target_tick: Tick,
    ) -> Result<GpuDurableFounderWrite, GameAppShellError> {
        self.clone_founder_into(
            destination,
            backend,
            manifest,
            source_state,
            target_organism_id,
            target_world_seed,
            target_tick,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn clone_founder_into(
        &self,
        destination: &Self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        source_state: &GpuBrainSaveState,
        target_organism_id: OrganismId,
        target_world_seed: u64,
        target_tick: Tick,
        breed: bool,
    ) -> Result<GpuDurableFounderWrite, GameAppShellError> {
        target_organism_id.validate()?;
        fail_if!(
            target_world_seed == 0 || source_state.organism_id == target_organism_id,
            ScaffoldContractError::BrainOwnershipMismatch
        );
        source_state.sleep.validate_contract()?;
        fail_if!(
            !matches!(source_state.sleep.phase, alife_core::SleepPhase::Awake | alife_core::SleepPhase::Waking),
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        fail_if!(
            breed
                && (source_state.pending_eligibility.is_some()
                    || source_state.pending_experience_transaction.is_some()
                    || source_state.memory.retained_learning.is_some()),
            ScaffoldContractError::LearningEvidenceMismatch
        );
        let restored = self.restore_brain(backend, manifest, source_state)?;
        let source_parts =
            snapshot_and_remove(backend, restored.receipt.handle, source_state.checkpoint_tick)?.into_parts();
        let durable_state = restored
            .exact_cognitive_state
            .as_ref()
            .map(ExactCognitiveCheckpointState::to_durable_founder)
            .transpose()?;
        let (memory, topology, language) = if breed {
            // Concept maps and the utterance ledger mix general associations
            // with personal facts, world IDs and sequence-bound receipts.
            (
                restored.memory.for_promoted_founder(target_organism_id)?,
                TopologySidecar::new_profiled(
                    target_organism_id,
                    source_state.sensor_profile,
                    *restored.topology.config(),
                )?,
                LanguageGroundingLedger::default(),
            )
        } else {
            (
                restored.memory.durable_founder_clone(target_organism_id)?,
                restored.topology.durable_founder_clone(target_organism_id)?,
                restored.language_grounding,
            )
        };
        let tracked_objects = TrackedObjectRegistrySaveState {
            schema_version: TRACKED_OBJECT_REGISTRY_SAVE_SCHEMA_VERSION,
            world_seed: target_world_seed,
            organism_id: target_organism_id,
            capacity: restored.tracked_objects.capacity,
            next_id: initial_tracked_object_id(target_world_seed, target_organism_id.raw()),
            records: Vec::new(),
        };
        tracked_objects.validate_contract()?;
        let statistics = PassiveLifeStatistics::new(target_organism_id, target_tick)?;
        let next_experience_sequence_raw =
            memory.latest_durable_sequence_raw().checked_add(1).ok_or(ScaffoldContractError::ScalarOutOfRange)?.max(1);

        let learned_lifetime = if source_parts.active_weight_bank == 0 {
            source_parts.lifetime_bank_0_bits
        } else {
            source_parts.lifetime_bank_1_bits
        };
        let (phenotype, compiler_inputs) = (restored.phenotype, restored.compiler_inputs);
        let fresh_handle = backend.insert_brain(target_organism_id, phenotype.clone())?;
        let mut fresh_parts = snapshot_and_remove(backend, fresh_handle, target_tick)?.into_parts();
        let live_topology = if breed {
            let graph = self.promoted_topology(manifest, source_state)?;
            // A committed structural edit can change the physical width and
            // ordering. Move the learned banks with that exact address map.
            fail_if!(
                learned_lifetime.len() != graph.total_synapse_count as usize,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
            fresh_parts.fast_bank_0_bits = vec![0; learned_lifetime.len()];
            fresh_parts.fast_bank_1_bits = vec![0; learned_lifetime.len()];
            fresh_parts.recurrent_eligibility_bank_0_bits = vec![0; graph.recurrent_synapse_count as usize];
            fresh_parts.recurrent_eligibility_bank_1_bits = vec![0; graph.recurrent_synapse_count as usize];
            fresh_parts.decoder_eligibility_bank_0_bits = vec![0; graph.decoder_synapse_count as usize];
            fresh_parts.decoder_eligibility_bank_1_bits = vec![0; graph.decoder_synapse_count as usize];
            Some(graph)
        } else {
            fail_if!(
                fresh_parts.lifetime_bank_0_bits.len() != learned_lifetime.len(),
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
            None
        };
        fresh_parts.lifetime_bank_0_bits.clone_from(&learned_lifetime);
        fresh_parts.lifetime_bank_1_bits = learned_lifetime;
        let request = GpuBrainRestoreRequest::try_new(GpuBrainCheckpointSnapshot::try_from_parts(fresh_parts)?)?;
        let target_handle = match live_topology {
            Some(graph) => {
                backend.restore_brain_with_live_topology(target_organism_id, phenotype.clone(), graph, request)?
            }
            None => backend.restore_brain(target_organism_id, phenotype.clone(), request)?,
        }
        .handle;

        let checkpoint = destination.capture_brain(
            backend,
            target_handle,
            &phenotype,
            &compiler_inputs,
            SleepState::awake_at(target_tick),
            target_tick,
            None,
            GpuBrainSidecarCapture {
                sensor_profile: source_state.sensor_profile,
                memory: &memory,
                topology: &topology,
                tracked_objects,
                language_grounding: &language,
                life_statistics: &statistics,
                legacy_nano512_compatibility_receipt: restored.legacy_nano512_compatibility_receipt.as_ref(),
                retained_learning: None,
            },
        );
        let removal = backend.remove_brain(target_handle);
        let mut checkpoint = checkpoint?;
        let durable_cognitive_state =
            durable_state.as_ref().map(|s| checkpoint.attach_durable_founder_state(destination, s)).transpose()?;
        removal?;
        Ok(GpuDurableFounderWrite {
            checkpoint,
            phenotype,
            compiler_inputs,
            next_experience_sequence_raw,
            durable_cognitive_state,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "capture binds exact neural state to its compiler inputs, sealed tick, and sidecars"
    )]
    pub fn capture_brain(
        &self,
        backend: &mut GpuAuthoritativeSession,
        handle: GpuBrainHandle,
        phenotype: &BrainPhenotype,
        compiler_inputs: &PhenotypeCompilerInputs,
        sleep: SleepState,
        checkpoint_tick: Tick,
        pending_transaction: Option<&ExperiencePatchBuilder>,
        sidecars: GpuBrainSidecarCapture<'_>,
    ) -> Result<GpuBrainCheckpointWrite, GameAppShellError> {
        self.capture_brain_inner(
            Some(backend),
            handle,
            Source::Borrowed(phenotype, compiler_inputs),
            sleep,
            checkpoint_tick,
            pending_transaction,
            &[],
            sidecars,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_brain_with_runtime_replay_state(
        &self,
        backend: &mut GpuAuthoritativeSession,
        handle: GpuBrainHandle,
        phenotype: &Arc<BrainPhenotype>,
        compiler_inputs: &Arc<PhenotypeCompilerInputs>,
        sleep: SleepState,
        checkpoint_tick: Tick,
        pending_transaction: Option<&ExperiencePatchBuilder>,
        replay_patches: &[ExperiencePatch],
        sidecars: GpuBrainSidecarCapture<'_>,
    ) -> Result<GpuBrainCheckpointWrite, GameAppShellError> {
        self.capture_brain_inner(
            Some(backend),
            handle,
            Source::Shared(phenotype, compiler_inputs),
            sleep,
            checkpoint_tick,
            pending_transaction,
            replay_patches,
            sidecars,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_brain_from_exact_population_capture(
        &self,
        handle: GpuBrainHandle,
        phenotype: &Arc<BrainPhenotype>,
        compiler_inputs: &Arc<PhenotypeCompilerInputs>,
        sleep: SleepState,
        checkpoint_tick: Tick,
        pending_transaction: Option<&ExperiencePatchBuilder>,
        replay_patches: &[ExperiencePatch],
        sidecars: GpuBrainSidecarCapture<'_>,
        captured: &GpuExactPopulationCaptureRowV1,
        context: &GpuExactCheckpointTransactionContextV1,
    ) -> Result<GpuBrainCheckpointWrite, GameAppShellError> {
        self.capture_brain_inner(
            None,
            handle,
            Source::Shared(phenotype, compiler_inputs),
            sleep,
            checkpoint_tick,
            pending_transaction,
            replay_patches,
            sidecars,
            Some((captured, context)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_brain_inner(
        &self,
        mut backend: Option<&mut GpuAuthoritativeSession>,
        handle: GpuBrainHandle,
        source: Source<'_>,
        sleep: SleepState,
        checkpoint_tick: Tick,
        pending_transaction: Option<&ExperiencePatchBuilder>,
        replay_patches: &[ExperiencePatch],
        sidecars: GpuBrainSidecarCapture<'_>,
        captured: Option<(&GpuExactPopulationCaptureRowV1, &GpuExactCheckpointTransactionContextV1)>,
    ) -> Result<GpuBrainCheckpointWrite, GameAppShellError> {
        sleep.validate_contract()?;
        let (phenotype, compiler_inputs) = source.parts();
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        let immutable = source.prepare(self, &capacity)?;
        validate_nano512_foundation_authority(
            phenotype,
            compiler_inputs,
            sidecars.legacy_nano512_compatibility_receipt,
        )?;
        fail_if!(
            phenotype.phenotype_hash() != handle.phenotype_hash()
                || handle.class_id() != phenotype.brain_class_id()
                || handle.organism_id().raw() == 0
                || sidecars.sensor_profile.profile()? != phenotype.sensor_profile()
                || sidecars.memory.organism_id() != handle.organism_id()
                || sidecars.memory.profile() != sidecars.sensor_profile
                || sidecars.topology.organism_id() != handle.organism_id()
                || sidecars.topology.profile() != sidecars.sensor_profile
                || sidecars.tracked_objects.organism_id != handle.organism_id()
                || sidecars.life_statistics.organism_id() != handle.organism_id(),
            ScaffoldContractError::BrainOwnershipMismatch
        );
        let (live_topology, snapshot) = match captured {
            Some((row, ctx)) => {
                ctx.validate_for(&capacity)?;
                let id = row.identity();
                fail_if!(
                    (id.organism_id, id.class_id, id.slot, id.slot_generation, id.phenotype_hash)
                        != (
                            handle.organism_id(),
                            handle.class_id(),
                            handle.slot(),
                            handle.generation(),
                            handle.phenotype_hash()
                        ),
                    ScaffoldContractError::BrainOwnershipMismatch
                );
                decode_exact_population_capture_row(row, checkpoint_tick, &capacity)?
            }
            None => {
                let b = backend.as_deref_mut().ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                let topo = b.checkpoint_live_topology(handle)?;
                topo.validate_for_capacity(&capacity)?;
                (topo, b.snapshot_brain(handle, checkpoint_tick)?)
            }
        };
        let checkpoint_digest = snapshot.canonical_digest();
        let parts = snapshot.into_parts();
        let pending_checkpoint = parts.pending_eligibility.map(pending_checkpoint_from_parts).transpose()?;
        sidecars.tracked_objects.validate_contract()?;
        sidecars.language_grounding.validate_contract()?;
        sidecars.life_statistics.validate_contract()?;
        match (pending_checkpoint, pending_transaction, sidecars.retained_learning.as_ref()) {
            (None, None, None) => {}
            (Some(pending), Some(builder), None) => validate_pending_transaction(builder, handle, pending)?,
            (Some(pending), None, Some(r)) => {
                r.sealed_patch.validate_contract()?;
                fail_if!(
                    r.sealed_patch.pre_action().organism_id != handle.organism_id()
                        || r.sealed_patch.header().sensor_profile.identity() != sidecars.sensor_profile
                        || !matches!(
                            r.last_error_code,
                            "learning-evidence-mismatch" | "neural-backend-unavailable" | "other-contract-failure"
                        )
                        || pending.originating_tick != r.sealed_patch.pre_action().tick
                        || pending.frame_digest != r.sealed_patch.decision().neural_evidence()?.frame_digest,
                    ScaffoldContractError::LearningEvidenceMismatch
                );
            }
            _ => return Err(ScaffoldContractError::LearningEvidenceMismatch.into()),
        }

        let mut entries = Vec::with_capacity(16);
        let assets = immutable.write(self)?;
        let (immutable_phenotype, phenotype_entry) = assets.phenotype;
        let (phenotype_compiler_inputs, inputs_entry) = assets.inputs;
        entries.extend([phenotype_entry, inputs_entry]);
        let live_structural_topology = self.put_json("live-structural-topology", &live_topology, &mut entries)?;

        let p_hash = phenotype.phenotype_hash();
        let activation = seal_asset!(PortableActivationBanksV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            phenotype_hash: parts.phenotype_hash,
            neuron_count: live_topology.neuron_count,
            active_side: parts.active_activation_side,
            logical_dispatch_generation: parts.logical_dispatch_generation,
            activation_a_bits: parts.activation_a_bits,
            activation_b_bits: parts.activation_b_bits,
            canonical_digest: [0; 4],
        });
        let homeostasis = seal_asset!(PortableNeuronHomeostasisV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            phenotype_hash: parts.phenotype_hash,
            neuron_count: live_topology.neuron_count,
            lanes_per_neuron: GPU_BRAIN_HOMEOSTASIS_LANES_PER_NEURON,
            value_bits: parts.neuron_homeostasis_bits,
            canonical_digest: [0; 4],
        });
        let (lifetime, fast, eligibility, journal) = encode_bank_assets(
            phenotype,
            &live_topology,
            BankEncodeInput {
                weight_gen: parts.active_weight_generation,
                weight_bank: parts.active_weight_bank,
                elig_active_gen: parts.active_eligibility_generation,
                elig_inactive_gen: parts.inactive_eligibility_generation,
                elig_bank: parts.active_eligibility_bank,
                replay_gen: parts.replay_journal_generation,
                replay_cursor: parts.replay_journal_cursor,
                replay_count: parts.replay_journal_event_count,
                lifetime_0: parts.lifetime_bank_0_bits,
                lifetime_1: parts.lifetime_bank_1_bits,
                fast_0: parts.fast_bank_0_bits,
                fast_1: parts.fast_bank_1_bits,
                rec_elig_0: parts.recurrent_eligibility_bank_0_bits,
                rec_elig_1: parts.recurrent_eligibility_bank_1_bits,
                dec_elig_0: parts.decoder_eligibility_bank_0_bits,
                dec_elig_1: parts.decoder_eligibility_bank_1_bits,
                replay: PhysicalReplayParts {
                    events: parts.replay_events,
                    spans: parts.replay_spans,
                    samples: parts.replay_samples,
                },
            },
        )?;
        let replay = PortableRuntimeReplayStateV1 {
            schema_version: RUNTIME_REPLAY_STATE_SCHEMA_VERSION,
            journal,
            replay_patches: replay_patches.to_vec(),
        };
        validate_runtime_replay_state(handle.organism_id(), &replay)?;

        let activation_state = self.put_json("activation", &activation, &mut entries)?;
        let neuron_homeostasis = self.put_json("homeostasis", &homeostasis, &mut entries)?;
        let lifetime_weights = self.put_json("lifetime", &lifetime, &mut entries)?;
        let fast_weights = self.put_json("fast", &fast, &mut entries)?;
        let eligibility_ref = self.put_json("eligibility", &eligibility, &mut entries)?;
        let replay_journal = self.put_json("replay-journal", &replay, &mut entries)?;

        let pending_experience_transaction = pending_transaction
            .map(|b| {
                self.put_json(
                    "pending-transaction",
                    &PendingExperienceTransactionV1 {
                        schema_version: PENDING_TRANSACTION_SCHEMA_VERSION,
                        builder: b.clone(),
                    },
                    &mut entries,
                )
            })
            .transpose()?;

        let active_memory_ref = self.put_json("memory-active", &sidecars.memory.export_active_bank()?, &mut entries)?;
        let staged_memory_ref = sidecars
            .memory
            .export_staged_bank()?
            .as_ref()
            .map(|a| self.put_json("memory-staged", a, &mut entries))
            .transpose()?;
        let retained_learning = match sidecars.retained_learning {
            Some(r) => Some(RetainedLearningRecoverySaveState {
                schema_version: alife_world::persistence::RETAINED_LEARNING_RECOVERY_SAVE_SCHEMA_VERSION,
                organism_id_raw: handle.organism_id().raw(),
                pending: pending_checkpoint.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?,
                sealed_patch_asset: self.put_json("retained-learning-patch", r.sealed_patch, &mut entries)?,
                neural_receptor_frame_asset: self.put_json(
                    "retained-learning-receptors",
                    r.neural_receptors,
                    &mut entries,
                )?,
                attempts: r.attempts,
                last_error_code: r.last_error_code.to_string(),
            }),
            None => None,
        };
        let memory = MemorySidecarSaveState::from_sidecar(
            sidecars.memory,
            active_memory_ref,
            staged_memory_ref,
            retained_learning,
        )?;
        let portable_topology = sidecars.topology.export_portable()?;
        let topology_asset_ref = self.put_json("topology-sidecar", &portable_topology, &mut entries)?;
        let topology = TopologySidecarSaveSummary::from_asset(&portable_topology, topology_asset_ref)?;

        let (sleep_assets, backend_provenance, runtime_profile, activity_policy, activity_snapshot) = match captured {
            Some((row, ctx)) => (
                self.capture_sleep_assets_with(
                    &mut (),
                    phenotype,
                    &live_topology,
                    sleep,
                    &mut entries,
                    |_| Ok(decode_exact_population_sleep_replay(row, checkpoint_tick, &capacity)?),
                    |_, req, staged| {
                        Ok(decode_exact_population_completed_sleep_staging(
                            row,
                            checkpoint_tick,
                            &capacity,
                            req,
                            staged,
                        )?
                        .into_parts())
                    },
                )?,
                ctx.backend_provenance.clone(),
                ctx.runtime_profile,
                ctx.activity_policy,
                row.activity_snapshot().clone(),
            ),
            None => {
                let b = backend.ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                let sa = self.capture_sleep_assets_with(
                    b,
                    phenotype,
                    &live_topology,
                    sleep,
                    &mut entries,
                    |b| Ok(b.build_sleep_replay_batch(handle)?),
                    |b, req, staged| Ok(b.snapshot_completed_sleep_staging(handle, req, staged)?.into_parts()),
                )?;
                (
                    sa,
                    current_backend_provenance(b, &capacity)?,
                    *b.runtime_profile(),
                    *b.activity_policy(),
                    b.snapshot_activity_state(handle)?,
                )
            }
        };
        let mut throttle_seq = portable_activity_checkpoint_from_snapshot(&activity_snapshot)?;
        let throttle_sequence_asset = self.put_json("throttle-sequence", &throttle_seq, &mut entries)?;
        let last_checkpoint = throttle_seq.pop();
        let throttle_replay = ThrottleReplaySaveState::try_new(
            ThrottleReplaySaveInput {
                schema_version: THROTTLE_REPLAY_SAVE_SCHEMA_VERSION,
                policy_version: activity_policy.policy_version,
                next_sequence_cursor: activity_snapshot.next_sequence_cursor,
                last_committed_sequence_cursor: last_checkpoint.as_ref().map(|c| c.sequence_cursor),
                policy_digest: activity_policy.policy_digest,
                next_completed_gpu_time_ns: activity_snapshot.next_completed_gpu_time_ns,
                brain_atp_q16: activity_snapshot.brain_atp_q16,
                last_world_atp_tick: activity_snapshot.last_world_atp_tick,
            },
            throttle_sequence_asset,
            last_checkpoint,
        )?;
        let save_state = GpuBrainSaveState {
            schema_version: GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION,
            organism_id: handle.organism_id(),
            phenotype_hash: p_hash,
            capacity_class_id: phenotype.brain_class_id(),
            sensor_profile: sidecars.sensor_profile,
            immutable_phenotype,
            phenotype_compiler_inputs,
            live_structural_topology: Some(live_structural_topology),
            legacy_nano512_compatibility_receipt: sidecars.legacy_nano512_compatibility_receipt.cloned(),
            active_weight_generation: parts.active_weight_generation,
            active_weight_bank: parts.active_weight_bank,
            active_eligibility_bank: parts.active_eligibility_bank,
            learning_transaction_generation: parts.learning_transaction_generation,
            lifetime_weights,
            fast_weights,
            eligibility: eligibility_ref,
            replay_journal,
            replay_journal_generation: parts.replay_journal_generation,
            replay_journal_cursor: parts.replay_journal_cursor,
            replay_journal_event_count: parts.replay_journal_event_count,
            activation_state,
            neuron_homeostasis,
            checkpoint_tick,
            exact_cognitive_state: None,
            last_learning_replay_key: parts.last_learning_replay_key,
            pending_eligibility: pending_checkpoint,
            pending_experience_transaction,
            memory,
            topology,
            tracked_objects: sidecars.tracked_objects,
            language_grounding: sidecars.language_grounding.clone(),
            life_statistics: Some(sidecars.life_statistics.clone()),
            sleep,
            sleep_assets,
            backend_provenance,
            runtime_profile_id: runtime_profile.profile_id,
            runtime_profile_digest: runtime_profile.canonical_digest()?,
            activity_policy_version: activity_policy.policy_version,
            activity_policy_digest: activity_policy.policy_digest,
            throttle_replay,
        };
        save_state.validate()?;
        Ok(GpuBrainCheckpointWrite { save_state, manifest_entries: entries, checkpoint_digest })
    }

    pub fn restore_brain(
        &self,
        backend: &mut GpuAuthoritativeSession,
        manifest: &AssetManifest,
        state: &GpuBrainSaveState,
    ) -> Result<RestoredGpuBrainCheckpoint, GameAppShellError> {
        let provenance = validate_restore_inputs(backend, state)?;
        self.begin_restore(manifest)?.restore_brain(backend, state, &provenance)
    }

    /// Validate the whole asset inventory once before installing any resident.
    pub fn begin_restore<'a>(
        &'a self,
        manifest: &'a AssetManifest,
    ) -> Result<GpuCheckpointRestore<'a>, GameAppShellError> {
        manifest.validate_with_root(self.root())?;
        Ok(GpuCheckpointRestore { store: self, manifest })
    }
}

fn prepared_state_digest(state: &GpuBrainSaveState) -> Result<[u64; 4], GameAppShellError> {
    let mut builder = alife_core::CanonicalDigestBuilder::new(b"alife.gpu.prepared-exact-restore-state.v1");
    builder.write_bytes(&serde_json::to_vec(state)?);
    Ok(builder.finish256())
}

// On the single-brain API, reject bad state before opening any manifest files.
fn validate_restore_inputs(
    backend: &GpuAuthoritativeSession,
    state: &GpuBrainSaveState,
) -> Result<GpuBackendProvenanceSave, GameAppShellError> {
    validate_restore_inputs_with_meta(backend.hardware_receipt(), backend.runtime_budget(), state)
}

fn validate_restore_inputs_with_meta(
    hardware: &alife_gpu_backend::GpuHardwareReceipt,
    budget: &alife_gpu_backend::GpuRuntimeBudget,
    state: &GpuBrainSaveState,
) -> Result<GpuBackendProvenanceSave, GameAppShellError> {
    let capacity = BrainCapacityClass::production_for_id(state.capacity_class_id)?;
    let provenance = backend_provenance_from_receipt_and_budget(hardware, budget, &capacity)?;
    state.validate()?;
    Ok(provenance)
}

impl GpuCheckpointRestore<'_> {
    pub fn restore_exact_brain(
        &self,
        backend: &mut GpuAuthoritativeSession,
        state: &GpuBrainSaveState,
    ) -> Result<RestoredGpuBrainCheckpoint, GameAppShellError> {
        fail_if!(state.exact_cognitive_state.is_none(), ScaffoldContractError::MissingPhaseData);
        let provenance = validate_restore_inputs(backend, state)?;
        self.restore_brain(backend, state, &provenance)
    }

    /// Prepares a batch of exact-brain restore closures on CPU workers without
    /// touching GPU state, preserving exact input-order error precedence.
    pub fn prepare_exact_brains(
        &self,
        backend: &GpuAuthoritativeSession,
        states: &[&GpuBrainSaveState],
    ) -> Result<Vec<PreparedExactBrainRestore>, GameAppShellError> {
        let slots = self.prepare_exact_brains_ordered(backend, states);
        let mut prepared = Vec::with_capacity(states.len());
        for slot in slots {
            match slot {
                Some(Ok(item)) => prepared.push(item),
                Some(Err(err)) => return Err(err),
                None => unreachable!("worker exited before completing earlier restore slot"),
            }
        }
        Ok(prepared)
    }

    /// Prepares a batch of exact-brain restore closures on CPU workers and
    /// returns per-slot outcomes in input order so callers can interleave
    /// earlier residents' binding and installation errors before later slots.
    pub fn prepare_exact_brains_ordered(
        &self,
        backend: &GpuAuthoritativeSession,
        states: &[&GpuBrainSaveState],
    ) -> Vec<Option<Result<PreparedExactBrainRestore, GameAppShellError>>> {
        self.prepare_exact_brains_slots_with_meta(
            backend.hardware_receipt(),
            backend.runtime_budget(),
            backend.runtime_profile(),
            backend.activity_policy(),
            states,
        )
    }

    fn prepare_exact_brains_slots_with_meta(
        &self,
        hardware: &alife_gpu_backend::GpuHardwareReceipt,
        budget: &alife_gpu_backend::GpuRuntimeBudget,
        runtime_profile: &GpuRuntimeProfile,
        activity_policy: &BrainActivityPolicyV1,
        states: &[&GpuBrainSaveState],
    ) -> Vec<Option<Result<PreparedExactBrainRestore, GameAppShellError>>> {
        let prepare_one = |state: &GpuBrainSaveState| -> Result<PreparedExactBrainRestore, GameAppShellError> {
            fail_if!(state.exact_cognitive_state.is_none(), ScaffoldContractError::MissingPhaseData);
            let provenance = validate_restore_inputs_with_meta(hardware, budget, state)?;
            let state_digest = prepared_state_digest(state)?;
            let closure =
                self.prepare_portable_restore_closure(state, &provenance, runtime_profile, activity_policy)?;
            Ok(PreparedExactBrainRestore {
                organism_id: state.organism_id,
                phenotype_hash: state.phenotype_hash,
                checkpoint_tick: state.checkpoint_tick,
                state_digest,
                provenance,
                runtime_profile: *runtime_profile,
                activity_policy: *activity_policy,
                store_root: self.store.root().to_path_buf(),
                closure,
            })
        };
        type PreparedRestoreResult = Result<PreparedExactBrainRestore, GameAppShellError>;
        let worker_count = std::thread::available_parallelism().map(usize::from).unwrap_or(1).min(8).min(states.len());
        if states.len() <= 1 || worker_count <= 1 {
            let mut out = Vec::with_capacity(states.len());
            for &state in states {
                let outcome = prepare_one(state);
                let is_err = outcome.is_err();
                out.push(Some(outcome));
                if is_err {
                    out.resize_with(states.len(), || None);
                    break;
                }
            }
            return out;
        }
        let next_index = AtomicUsize::new(0);
        let earliest_err = AtomicUsize::new(usize::MAX);
        let slots: Vec<Mutex<Option<PreparedRestoreResult>>> = (0..states.len()).map(|_| Mutex::new(None)).collect();
        {
            let run_worker = || loop {
                let index = next_index.fetch_add(1, Ordering::Relaxed);
                if index >= states.len() || index >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                let outcome = prepare_one(states[index]);
                let is_err = outcome.is_err();
                *slots[index].lock().expect("prepare exact brain slot mutex poisoned") = Some(outcome);
                if is_err {
                    earliest_err.fetch_min(index, Ordering::Release);
                }
            };
            std::thread::scope(|scope| {
                for _ in 0..worker_count - 1 {
                    scope.spawn(run_worker);
                }
                run_worker();
            });
        }
        slots.into_iter().map(|slot| slot.into_inner().expect("prepare exact brain slot mutex poisoned")).collect()
    }

    pub fn install_prepared_exact_brain(
        &self,
        backend: &mut GpuAuthoritativeSession,
        state: &GpuBrainSaveState,
        prepared: PreparedExactBrainRestore,
    ) -> Result<RestoredGpuBrainCheckpoint, GameAppShellError> {
        self.validate_prepared_exact_brain_binding(backend, state, &prepared)?;
        self.install_portable_restore_closure(backend, state, prepared.closure)
    }

    /// Installs a batch of prepared exact-brain checkpoints (none of which have
    /// `Submitted`/`Completed` sleep jobs) using parallel CPU upload compilation
    /// and a single batched GPU upload + fence, preserving exact sequential
    /// intra- and inter-resident error order and caller error variants.
    pub fn install_prepared_exact_brains_batch_with_precommit<T, E, P, S>(
        &self,
        backend: &mut GpuAuthoritativeSession,
        states: &[&GpuBrainSaveState],
        prepared: Vec<PreparedExactBrainRestore>,
        parallel_precommit: P,
        mut sequential_precommit: S,
    ) -> Result<Vec<(RestoredGpuBrainCheckpoint, T)>, E>
    where
        E: From<GameAppShellError>,
        P: FnOnce(&[&PreparedExactBrainRestore]) -> Vec<Option<Result<T, E>>>,
        S: FnMut(usize, &mut T) -> Result<(), E>,
    {
        if states.len() != prepared.len() {
            return Err(GameAppShellError::from(ScaffoldContractError::BrainOwnershipMismatch).into());
        }
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let mut valid_5a_len = 0usize;
        let mut err_5a = None;
        for (&state, item) in states.iter().zip(&prepared) {
            let check = self.validate_prepared_exact_brain_binding(backend, state, item).and_then(|()| {
                fail_if!(
                    matches!(
                        state.sleep.consolidation,
                        ConsolidationState::Submitted { .. } | ConsolidationState::Completed { .. }
                    ),
                    ScaffoldContractError::ConsolidationGenerationMismatch
                );
                Ok(())
            });
            match check {
                Ok(()) => valid_5a_len += 1,
                Err(error) => {
                    err_5a = Some(error);
                    break;
                }
            }
        }
        if valid_5a_len == 0 {
            let error =
                err_5a.unwrap_or_else(|| GameAppShellError::from(ScaffoldContractError::BrainOwnershipMismatch));
            return Err(error.into());
        }
        let refs: Vec<&PreparedExactBrainRestore> = prepared[..valid_5a_len].iter().collect();
        let mut precommit_results = parallel_precommit(&refs);
        if precommit_results.len() != valid_5a_len {
            return Err(GameAppShellError::from(ScaffoldContractError::BrainOwnershipMismatch).into());
        }
        let mut batch_items = Vec::with_capacity(valid_5a_len);
        let mut closures_tail = Vec::with_capacity(valid_5a_len);
        let mut has_pending_elig = Vec::with_capacity(valid_5a_len);
        let mut err_req = None;
        for (&state, item) in states[..valid_5a_len].iter().zip(prepared.into_iter().take(valid_5a_len)) {
            let c = item.closure;
            let pending_present = c.checkpoint.has_pending_eligibility();
            let request = match GpuBrainRestoreRequest::try_new(c.checkpoint) {
                Ok(request) => request,
                Err(error) => {
                    err_req = Some(GameAppShellError::from(error));
                    break;
                }
            };
            batch_items.push(GpuBrainBatchRestoreItem {
                organism_id: state.organism_id,
                phenotype: c.phenotype.clone(),
                live_topology: c.live_topology,
                request,
            });
            has_pending_elig.push(pending_present);
            closures_tail.push((
                c.phenotype,
                c.compiler_inputs,
                c.memory,
                c.topology,
                c.retained_learning,
                c.exact_cognitive_state,
                c.replay_patches,
                c.live_total_synapse_count,
            ));
        }
        if batch_items.is_empty() {
            let error =
                err_req.unwrap_or_else(|| GameAppShellError::from(ScaffoldContractError::BrainOwnershipMismatch));
            return Err(error.into());
        }
        let gpu_batch = backend.prepare_brains_restore_batch(batch_items).map_err(GameAppShellError::from)?;
        let valid_5b_len = gpu_batch.valid_prefix_len();

        let mut validated_precommit = Vec::with_capacity(valid_5b_len);
        for i in 0..valid_5b_len {
            let state = states[i];
            let pending_transaction = self.validate_batch_item_post_restore_cpu(
                backend.activity_policy(),
                state,
                &closures_tail[i].0,
                closures_tail[i].7,
                closures_tail[i].4.is_some(),
                has_pending_elig[i],
            )?;
            let mut pre = precommit_results[i]
                .take()
                .ok_or_else(|| GameAppShellError::from(ScaffoldContractError::BrainOwnershipMismatch))??;
            sequential_precommit(i, &mut pre)?;
            validated_precommit.push((pending_transaction, pre));
        }
        if gpu_batch.has_error() {
            let (_, error) = gpu_batch
                .into_first_error()
                .ok_or_else(|| GameAppShellError::from(ScaffoldContractError::NeuralBackendUnavailable))?;
            return Err(GameAppShellError::from(error).into());
        }
        if let Some(error) = err_req {
            return Err(error.into());
        }
        if let Some(error) = err_5a {
            return Err(error.into());
        }

        let receipts = backend.commit_prepared_brains_restore_batch(gpu_batch).map_err(GameAppShellError::from)?;
        for (index, receipt) in receipts.iter().enumerate() {
            if let Err(error) =
                backend.restore_activity_state(receipt.handle, portable_activity_restore_input(states[index]))
            {
                let mut first_cleanup_error = None;
                for cleanup_receipt in receipts.iter().rev() {
                    if let Err(cleanup_error) = cleanup_failed_restore(backend, cleanup_receipt) {
                        if first_cleanup_error.is_none() {
                            first_cleanup_error = Some(cleanup_error);
                        }
                    }
                }
                if let Some(cleanup_error) = first_cleanup_error {
                    backend.record_contract_failure(&cleanup_error);
                    backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                    return Err(GameAppShellError::InvalidProductionFrontend {
                        message: format!("GPU checkpoint restore failed: {error}; cleanup failed: {cleanup_error}"),
                    }
                    .into());
                }
                return Err(GameAppShellError::from(error).into());
            }
        }
        let mut restored = Vec::with_capacity(receipts.len());
        for (((state, receipt), tail), (pending_transaction, pre)) in
            states.iter().zip(receipts).zip(closures_tail).zip(validated_precommit)
        {
            let (
                phenotype,
                compiler_inputs,
                memory,
                topology,
                retained_learning,
                exact_cognitive_state,
                replay_patches,
                _,
            ) = tail;
            restored.push((
                RestoredGpuBrainCheckpoint {
                    receipt,
                    phenotype,
                    compiler_inputs,
                    legacy_nano512_compatibility_receipt: state.legacy_nano512_compatibility_receipt.clone(),
                    sleep: state.sleep,
                    pending_transaction,
                    memory,
                    topology,
                    tracked_objects: state.tracked_objects.clone(),
                    language_grounding: state.language_grounding.clone(),
                    life_statistics: state.life_statistics.clone(),
                    retained_learning,
                    exact_cognitive_state,
                    replay_patches,
                },
                pre,
            ));
        }
        Ok(restored)
    }

    fn validate_prepared_exact_brain_binding(
        &self,
        backend: &GpuAuthoritativeSession,
        state: &GpuBrainSaveState,
        prepared: &PreparedExactBrainRestore,
    ) -> Result<(), GameAppShellError> {
        fail_if!(state.exact_cognitive_state.is_none(), ScaffoldContractError::MissingPhaseData);
        let provenance = validate_restore_inputs(backend, state)?;
        fail_if!(
            (prepared.organism_id, prepared.phenotype_hash, prepared.checkpoint_tick)
                != (state.organism_id, state.phenotype_hash, state.checkpoint_tick)
                || prepared.state_digest != prepared_state_digest(state)?
                || prepared.store_root.as_path() != self.store.root(),
            ScaffoldContractError::BrainOwnershipMismatch
        );
        fail_if!(
            prepared.provenance != provenance
                || prepared.runtime_profile != *backend.runtime_profile()
                || prepared.activity_policy != *backend.activity_policy(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
        state.validate_asset_manifest(self.manifest)?;
        Ok(())
    }

    fn validate_batch_item_post_restore_cpu(
        &self,
        activity_policy: &BrainActivityPolicyV1,
        state: &GpuBrainSaveState,
        phenotype: &BrainPhenotype,
        live_total_synapse_count: u32,
        has_retained_learning: bool,
        has_checkpoint_pending_eligibility: bool,
    ) -> Result<Option<ExperiencePatchBuilder>, GameAppShellError> {
        self.validate_batch_post_restore_inputs(
            activity_policy,
            state.organism_id,
            state.phenotype_hash,
            state.capacity_class_id,
            &portable_activity_restore_input(state),
            state.pending_experience_transaction.as_ref(),
            state.pending_eligibility,
            state.sleep.consolidation,
            state.sleep_assets.replay_batch.as_ref(),
            phenotype,
            live_total_synapse_count,
            has_retained_learning,
            has_checkpoint_pending_eligibility,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_batch_post_restore_inputs(
        &self,
        activity_policy: &BrainActivityPolicyV1,
        organism_id: OrganismId,
        phenotype_hash: PhenotypeHash,
        capacity_class_id: alife_core::BrainClassId,
        activity_input: &GpuActivityRestoreInput,
        pending_experience_transaction: Option<&GpuBrainAssetRef>,
        pending_eligibility: Option<PendingEligibilityCheckpoint>,
        consolidation: ConsolidationState,
        replay_batch_asset: Option<&GpuBrainAssetRef>,
        phenotype: &BrainPhenotype,
        live_total_synapse_count: u32,
        has_retained_learning: bool,
        has_checkpoint_pending_eligibility: bool,
    ) -> Result<Option<ExperiencePatchBuilder>, GameAppShellError> {
        alife_gpu_backend::validate_activity_restore_device_free(
            activity_policy,
            organism_id,
            capacity_class_id,
            phenotype,
            activity_input,
        )?;
        let pending_transaction = match pending_experience_transaction {
            Some(asset_ref) => {
                let pending: PendingExperienceTransactionV1 = self.store.read_val(self.manifest, asset_ref)?;
                fail_if!(
                    pending.schema_version != PENDING_TRANSACTION_SCHEMA_VERSION,
                    ScaffoldContractError::LearningEvidenceMismatch
                );
                let saved = pending_eligibility.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
                validate_pending_transaction_identity(&pending.builder, organism_id, phenotype_hash, saved)?;
                Some(pending.builder)
            }
            None => None,
        };
        let shape_ok = if has_retained_learning {
            pending_transaction.is_none() && has_checkpoint_pending_eligibility
        } else {
            pending_transaction.is_some() == has_checkpoint_pending_eligibility
        };
        fail_if!(!shape_ok, ScaffoldContractError::LearningEvidenceMismatch);
        self.store.validate_non_staged_sleep_assets_cpu(
            self.manifest,
            consolidation,
            replay_batch_asset,
            phenotype,
            live_total_synapse_count,
        )?;
        Ok(pending_transaction)
    }

    fn restore_brain(
        &self,
        backend: &mut GpuAuthoritativeSession,
        state: &GpuBrainSaveState,
        provenance: &GpuBackendProvenanceSave,
    ) -> Result<RestoredGpuBrainCheckpoint, GameAppShellError> {
        let closure = self.prepare_portable_restore_closure(
            state,
            provenance,
            backend.runtime_profile(),
            backend.activity_policy(),
        )?;
        self.install_portable_restore_closure(backend, state, closure)
    }

    fn install_portable_restore_closure(
        &self,
        backend: &mut GpuAuthoritativeSession,
        state: &GpuBrainSaveState,
        c: PortableRestoreClosure,
    ) -> Result<RestoredGpuBrainCheckpoint, GameAppShellError> {
        let Self { store, manifest } = *self;
        let request = GpuBrainRestoreRequest::try_new(c.checkpoint)?;
        let receipt = match c.live_topology {
            Some(topo) => {
                backend.restore_brain_with_live_topology(state.organism_id, c.phenotype.clone(), topo, request)?
            }
            None => backend.restore_brain(state.organism_id, c.phenotype.clone(), request)?,
        };
        let post_restore = (|| -> Result<Option<ExperiencePatchBuilder>, GameAppShellError> {
            backend.restore_activity_state(receipt.handle, portable_activity_restore_input(state))?;
            let pending_transaction = match &state.pending_experience_transaction {
                Some(asset_ref) => {
                    let pending: PendingExperienceTransactionV1 = store.read_val(manifest, asset_ref)?;
                    fail_if!(
                        pending.schema_version != PENDING_TRANSACTION_SCHEMA_VERSION,
                        ScaffoldContractError::LearningEvidenceMismatch
                    );
                    let saved = state.pending_eligibility.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
                    validate_pending_transaction(&pending.builder, receipt.handle, saved)?;
                    Some(pending.builder)
                }
                None => None,
            };
            let shape_ok = if c.retained_learning.is_some() {
                pending_transaction.is_none() && receipt.pending_eligibility.is_some()
            } else {
                pending_transaction.is_some() == receipt.pending_eligibility.is_some()
            };
            fail_if!(!shape_ok, ScaffoldContractError::LearningEvidenceMismatch);
            store.restore_sleep_assets(
                backend,
                manifest,
                state,
                receipt.handle,
                &c.phenotype,
                c.live_total_synapse_count,
                c.live_recurrent_synapse_count,
                c.live_decoder_synapse_count,
            )?;
            Ok(pending_transaction)
        })();
        let pending_transaction = match post_restore {
            Ok(pt) => pt,
            Err(error) => {
                if let Err(cleanup_error) = cleanup_failed_restore(backend, &receipt) {
                    backend.record_contract_failure(&cleanup_error);
                    backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                    return Err(GameAppShellError::InvalidProductionFrontend {
                        message: format!("GPU checkpoint restore failed: {error}; cleanup failed: {cleanup_error}"),
                    });
                }
                return Err(error);
            }
        };
        Ok(RestoredGpuBrainCheckpoint {
            receipt,
            phenotype: c.phenotype,
            compiler_inputs: c.compiler_inputs,
            legacy_nano512_compatibility_receipt: state.legacy_nano512_compatibility_receipt.clone(),
            sleep: state.sleep,
            pending_transaction,
            memory: c.memory,
            topology: c.topology,
            tracked_objects: state.tracked_objects.clone(),
            language_grounding: state.language_grounding.clone(),
            life_statistics: state.life_statistics.clone(),
            retained_learning: c.retained_learning,
            exact_cognitive_state: c.exact_cognitive_state,
            replay_patches: c.replay_patches,
        })
    }

    fn prepare_portable_restore_closure(
        &self,
        state: &GpuBrainSaveState,
        current_provenance: &GpuBackendProvenanceSave,
        runtime_profile: &GpuRuntimeProfile,
        activity_policy: &BrainActivityPolicyV1,
    ) -> Result<PortableRestoreClosure, GameAppShellError> {
        let Self { store, manifest } = *self;
        state.validate_asset_manifest(manifest)?;
        let exact_cognitive_state =
            state.exact_cognitive_state.as_ref().map(|a| store.read_exact_cognitive_state(manifest, a)).transpose()?;
        fail_if!(
            exact_cognitive_state
                .as_ref()
                .and_then(|s| s.runtime_cognition.as_ref())
                .and_then(alife_core::RuntimeCognitionCheckpoint::profile)
                .is_some_and(|profile| profile != state.sensor_profile),
            ScaffoldContractError::InvalidMemoryQuery
        );
        fail_if!(
            exact_cognitive_state
                .as_ref()
                .is_some_and(|e| e.organism_id != state.organism_id || e.checkpoint_tick != state.checkpoint_tick),
            ScaffoldContractError::BrainOwnershipMismatch
        );
        let capacity = BrainCapacityClass::production_for_id(state.capacity_class_id)?;
        state.backend_provenance.validate_portable_restore_against(current_provenance)?;
        let saved_activity_policy =
            BrainActivityPolicyV1::for_version_and_digest(state.activity_policy_version, state.activity_policy_digest)
                .map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
        fail_if!(
            !runtime_profile
                .accepts_portable_checkpoint_profile(state.runtime_profile_id, state.runtime_profile_digest)?
                || saved_activity_policy.policy_version > activity_policy.policy_version,
            ScaffoldContractError::NeuralBackendUnavailable
        );
        let throttle_seq: Vec<PortableThrottleCheckpoint> =
            store.read_val(manifest, &state.throttle_replay.sequence_asset)?;
        for cp in &throttle_seq {
            cp.validate()?;
            fail_if!(
                (cp.organism_id_raw, cp.class_id_raw) != (state.organism_id.raw(), state.capacity_class_id.raw())
                    || cp.policy_version > state.activity_policy_version
                    || (cp.policy_version == state.activity_policy_version
                        && cp.policy_digest != state.activity_policy_digest),
                ScaffoldContractError::BrainActivitySequenceMismatch
            );
        }
        fail_if!(
            !throttle_seq.windows(2).all(|p| {
                p[0].sequence_cursor.checked_add(1) == Some(p[1].sequence_cursor)
                    && p[0].policy_version <= p[1].policy_version
            }) || throttle_seq.last() != state.throttle_replay.last_checkpoint.as_ref()
                || throttle_seq.is_empty() != state.throttle_replay.last_checkpoint.is_none(),
            ScaffoldContractError::BrainActivitySequenceMismatch
        );
        let compiler_inputs: PhenotypeCompilerInputs = store.read_val(manifest, &state.phenotype_compiler_inputs)?;
        compiler_inputs.validate_against(&capacity)?;
        let phenotype = self.verify_compiled_phenotype_asset(
            &state.immutable_phenotype,
            &compiler_inputs,
            &capacity,
            state.phenotype_hash,
            state.capacity_class_id,
        )?;
        validate_nano512_foundation_authority(
            &phenotype,
            &compiler_inputs,
            state.legacy_nano512_compatibility_receipt.as_ref(),
        )?;
        fail_if!(
            state.sensor_profile
                != SensorProfileIdentity {
                    profile_id: phenotype.sensor_profile().into(),
                    profile_schema_version: 1,
                    sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
                },
            ScaffoldContractError::SensorProfileMismatch
        );
        let live_topology = match &state.live_structural_topology {
            Some(asset_ref) => {
                let topo: GpuLiveTopologyCheckpointV1 = store.read_val(manifest, asset_ref)?;
                topo.validate_for_capacity(&capacity)?;
                fail_if!(
                    topo.phenotype_hash != phenotype.phenotype_hash() || topo.neuron_count != phenotype.neuron_count(),
                    ScaffoldContractError::InvalidSparseProjectionSchema
                );
                Some(topo)
            }
            None if state.schema_version == GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION => {
                let canonical = GpuV11Checkpoint::canonical_for_phenotype(&phenotype)?;
                let exact = exact_cognitive_state.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
                fail_if!(
                    exact.structural_plasticity.connection_count() != 0
                        || !exact.structural_edit_receipts.is_empty()
                        || exact.dendritic_branches != canonical.dendritic_branches
                        || exact.structural_plasticity != canonical.structural,
                    ScaffoldContractError::InvalidSparseProjectionSchema
                );
                None
            }
            None => return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into()),
        };
        if let (Some(exact), Some(topo)) = (&exact_cognitive_state, &live_topology) {
            fail_if!(
                exact.dendritic_branches != topo.v11_checkpoint.dendritic_branches
                    || exact.structural_plasticity != topo.v11_checkpoint.structural,
                ScaffoldContractError::InvalidSparseProjectionSchema
            );
        }
        let g = &phenotype.budgets().global;
        let (live_total_synapse_count, live_recurrent_synapse_count, live_decoder_synapse_count) =
            live_topology.as_ref().map_or(
                (g.total_synapses, g.recurrent_synapses, g.total_synapses.saturating_sub(g.recurrent_synapses)),
                |t| (t.total_synapse_count, t.recurrent_synapse_count, t.decoder_synapse_count),
            );

        let active_memory: PortableMemoryBankAssetV2 =
            store.read_val(manifest, &state.memory.compaction.active_bank_asset)?;
        let staged_memory: Option<PortableMemoryBankAssetV2> =
            state.memory.compaction.staged_bank_asset.as_ref().map(|r| store.read_val(manifest, r)).transpose()?;
        validate_memory_assets(state, &active_memory, staged_memory.as_ref())?;
        let memory = MemorySidecarState::restore_portable(
            state.sensor_profile,
            state.memory.compaction.checkpoint,
            active_memory,
            staged_memory,
        )?;

        let portable_topology: PortableTopologySidecarAssetV1 =
            store.read_val(manifest, &state.topology.summary_asset)?;
        fail_if!(
            TopologySidecarSaveSummary::from_asset(&portable_topology, state.topology.summary_asset.clone())?
                != state.topology,
            ScaffoldContractError::InvalidMemoryQuery
        );
        let topology = TopologySidecar::restore_portable(portable_topology)?;

        let retained_learning = match &state.memory.retained_learning {
            Some(r) => {
                let sealed_patch: ExperiencePatch = store.read_val(manifest, &r.sealed_patch_asset)?;
                let neural_receptors: NeuralReceptorFrame = store.read_val(manifest, &r.neural_receptor_frame_asset)?;
                sealed_patch.validate_contract()?;
                neural_receptors.validate_contract()?;
                fail_if!(
                    sealed_patch.pre_action().organism_id != state.organism_id
                        || sealed_patch.header().sensor_profile.identity() != state.sensor_profile
                        || state.pending_eligibility != Some(r.pending)
                        || r.pending.originating_tick != sealed_patch.pre_action().tick
                        || r.pending.frame_digest != sealed_patch.decision().neural_evidence()?.frame_digest
                        || neural_receptors.source_tick != sealed_patch.pre_action().tick,
                    ScaffoldContractError::LearningEvidenceMismatch
                );
                Some(RestoredRetainedLearning {
                    sealed_patch,
                    neural_receptors,
                    attempts: r.attempts,
                    last_error_code: r.last_error_code.clone(),
                })
            }
            None => None,
        };

        let activation: PortableActivationBanksV1 = store.read_val(manifest, &state.activation_state)?;
        let homeostasis: PortableNeuronHomeostasisV1 = store.read_val(manifest, &state.neuron_homeostasis)?;
        let lifetime: PortableDualWeightBankV1 = store.read_val(manifest, &state.lifetime_weights)?;
        let fast: PortableDualWeightBankV1 = store.read_val(manifest, &state.fast_weights)?;
        let eligibility: PortableEligibilityBanksV1 = store.read_val(manifest, &state.eligibility)?;
        let (replay, replay_patches) = store.read_runtime_replay(manifest, &state.replay_journal, state.organism_id)?;
        validate_main_assets(
            state,
            &phenotype,
            live_total_synapse_count,
            live_recurrent_synapse_count,
            live_decoder_synapse_count,
            &activation,
            &homeostasis,
            &lifetime,
            &fast,
            &eligibility,
            &replay,
        )?;
        let physical = decode_physical_replay(&replay)?;
        let checkpoint = GpuBrainCheckpointSnapshot::try_from_parts(GpuBrainCheckpointParts {
            schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
            organism_id: state.organism_id,
            phenotype_hash: state.phenotype_hash,
            checkpoint_tick: state.checkpoint_tick,
            active_activation_side: activation.active_side,
            logical_dispatch_generation: activation.logical_dispatch_generation,
            activation_a_bits: activation.activation_a_bits,
            activation_b_bits: activation.activation_b_bits,
            neuron_homeostasis_bits: homeostasis.value_bits,
            active_weight_generation: state.active_weight_generation,
            active_weight_bank: state.active_weight_bank,
            lifetime_bank_0_bits: lifetime.bank_0_bits,
            lifetime_bank_1_bits: lifetime.bank_1_bits,
            fast_bank_0_bits: fast.bank_0_bits,
            fast_bank_1_bits: fast.bank_1_bits,
            active_eligibility_generation: eligibility.active_generation,
            inactive_eligibility_generation: eligibility.inactive_generation,
            active_eligibility_bank: eligibility.active_bank,
            learning_transaction_generation: state.learning_transaction_generation,
            recurrent_eligibility_bank_0_bits: eligibility.recurrent_bank_0_bits,
            recurrent_eligibility_bank_1_bits: eligibility.recurrent_bank_1_bits,
            decoder_eligibility_bank_0_bits: eligibility.decoder_bank_0_bits,
            decoder_eligibility_bank_1_bits: eligibility.decoder_bank_1_bits,
            replay_journal_generation: replay.generation,
            replay_journal_cursor: replay.cursor,
            replay_journal_event_count: replay.event_count,
            replay_events: physical.events,
            replay_spans: physical.spans,
            replay_samples: physical.samples,
            last_learning_replay_key: state.last_learning_replay_key,
            pending_eligibility: state.pending_eligibility.map(pending_restore_parts).transpose()?,
        })?;
        Ok(PortableRestoreClosure {
            exact_cognitive_state,
            phenotype,
            compiler_inputs,
            memory,
            topology,
            retained_learning,
            replay_patches,
            live_topology,
            live_total_synapse_count,
            live_recurrent_synapse_count,
            live_decoder_synapse_count,
            checkpoint,
        })
    }

    fn verify_compiled_phenotype_asset(
        &self,
        asset_ref: &GpuBrainAssetRef,
        compiler_inputs: &PhenotypeCompilerInputs,
        capacity: &BrainCapacityClass,
        expected_hash: PhenotypeHash,
        expected_class_id: alife_core::BrainClassId,
    ) -> Result<BrainPhenotype, GameAppShellError> {
        let phenotype_bytes = self.store.read_verified_bytes(self.manifest, asset_ref)?;
        // Compile once and stream-compare against the verified disk bytes to avoid
        // a redundant full JSON deserialization + validation walk on valid checkpoints.
        let recompiled = match PhenotypeCompiler::compile_validated(compiler_inputs, capacity) {
            Ok(recompiled) => {
                if recompiled.phenotype_hash() == expected_hash
                    && recompiled.brain_class_id() == expected_class_id
                    && recompiled.compiler_inputs_digest() == compiler_inputs.canonical_digest()
                    && matches!(serialized_json_equals(&recompiled, &phenotype_bytes), Ok(true))
                {
                    return Ok(recompiled);
                }
                Ok(recompiled)
            }
            Err(err) => Err(err),
        };
        // Slow path: preserve exact deserialize / validate / compile error precedence on any mismatch.
        let phenotype: BrainPhenotype = serde_json::from_slice(&phenotype_bytes)?;
        phenotype.validate_against(capacity)?;
        let recompiled = recompiled?;
        fail_if!(
            phenotype.phenotype_hash() != expected_hash
                || phenotype.brain_class_id() != expected_class_id
                || phenotype.compiler_inputs_digest() != compiler_inputs.canonical_digest()
                || recompiled != phenotype
                || !serialized_json_equals(&recompiled, &phenotype_bytes)?,
            ScaffoldContractError::PhenotypeCompile
        );
        Ok(phenotype)
    }
}

impl GpuCheckpointAssetStore {
    #[cfg(feature = "hot-weight-workbench")]
    pub fn validate_portable_restore_closure_device_free(
        &self,
        manifest: &AssetManifest,
        state: &GpuBrainSaveState,
        provenance: &GpuBackendProvenanceSave,
        profile: &GpuRuntimeProfile,
        activity_policy: &BrainActivityPolicyV1,
    ) -> Result<WorkbenchPortableRestoreClosure, GameAppShellError> {
        state.validate()?;
        let checked = self.begin_restore(manifest)?.prepare_portable_restore_closure(
            state,
            provenance,
            profile,
            activity_policy,
        )?;
        alife_gpu_backend::validate_activity_restore_device_free(
            activity_policy,
            state.organism_id,
            state.capacity_class_id,
            &checked.phenotype,
            &portable_activity_restore_input(state),
        )?;
        GpuBrainRestoreRequest::try_new(checked.checkpoint.clone())?;
        let parts = checked.checkpoint.into_parts();
        let replay = parts.last_learning_replay_key.map_or(0, |k| k.sequence_id.raw());
        let next_durable_sequence = checked
            .memory
            .latest_durable_sequence_raw()
            .max(replay)
            .checked_add(1)
            .ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
        let exact = checked.exact_cognitive_state.ok_or(ScaffoldContractError::MissingPhaseData)?;
        fail_if!(
            parts.logical_dispatch_generation == u64::MAX
                || parts.active_eligibility_generation == u64::MAX
                || parts.replay_journal_generation == u64::MAX
                || next_durable_sequence == u64::MAX
                || parts.pending_eligibility.is_some()
                || exact.sleep_state != state.sleep
                || checked.live_topology.as_ref().is_none_or(|t| {
                    t.v11_checkpoint.pending_lifetime_synapse.is_some()
                        || t.v11_checkpoint.dendritic_branches != exact.dendritic_branches
                        || t.v11_checkpoint.structural != exact.structural_plasticity
                }),
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        Ok(WorkbenchPortableRestoreClosure {
            exact,
            phenotype: checked.phenotype,
            compiler_inputs: checked.compiler_inputs,
            next_durable_sequence,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_sleep_assets_with<C>(
        &self,
        ctx: &mut C,
        phenotype: &BrainPhenotype,
        live_topology: &GpuLiveTopologyCheckpointV1,
        sleep: SleepState,
        entries: &mut Vec<AssetManifestEntry>,
        build_replay: impl FnOnce(&mut C) -> Result<BoundedReplayBatch, GameAppShellError>,
        build_staging: impl FnOnce(
            &mut C,
            &alife_core::GpuConsolidationRequest,
            &alife_core::ConsolidationStagedOutput,
        ) -> Result<GpuCompletedSleepStagingInputParts, GameAppShellError>,
    ) -> Result<GpuSleepAssetState, GameAppShellError> {
        let mut assets = GpuSleepAssetState::default();
        let replay = if !matches!(sleep.consolidation, ConsolidationState::None | ConsolidationState::Committed { .. })
        {
            let replay = build_replay(ctx)?;
            validate_sleep_replay_state(sleep.consolidation, &replay)?;
            assets.replay_batch = Some(self.put_json("sleep-replay", &replay, entries)?);
            Some(replay)
        } else {
            None
        };
        if let ConsolidationState::Completed { request, staged } = sleep.consolidation {
            let replay = replay.as_ref().ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
            fail_if!(
                replay.canonical_digest != request.replay_digest,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
            let st = build_staging(ctx, &request, &staged)?;
            let (lifetime, fast, eligibility, journal) = encode_bank_assets(
                phenotype,
                live_topology,
                BankEncodeInput {
                    weight_gen: st.output_weight_generation,
                    weight_bank: st.output_weight_bank,
                    elig_active_gen: st.eligibility_reset_generation,
                    elig_inactive_gen: 0,
                    elig_bank: st.output_eligibility_bank,
                    replay_gen: st.replay_journal_generation,
                    replay_cursor: st.replay_journal_cursor,
                    replay_count: st.replay_journal_event_count,
                    lifetime_0: st.lifetime_bank_0_bits,
                    lifetime_1: st.lifetime_bank_1_bits,
                    fast_0: st.fast_bank_0_bits,
                    fast_1: st.fast_bank_1_bits,
                    rec_elig_0: st.recurrent_eligibility_bank_0_bits,
                    rec_elig_1: st.recurrent_eligibility_bank_1_bits,
                    dec_elig_0: st.decoder_eligibility_bank_0_bits,
                    dec_elig_1: st.decoder_eligibility_bank_1_bits,
                    replay: PhysicalReplayParts {
                        events: st.replay_events,
                        spans: st.replay_spans,
                        samples: st.replay_samples,
                    },
                },
            )?;
            assets.lifetime_staging = Some(self.put_json("lifetime-staging", &lifetime, entries)?);
            assets.fast_staging = Some(self.put_json("fast-staging", &fast, entries)?);
            assets.eligibility_staging = Some(self.put_json("eligibility-staging", &eligibility, entries)?);
            assets.replay_journal_staging = Some(self.put_json("replay-staging", &journal, entries)?);
        }
        Ok(assets)
    }

    fn validate_non_staged_sleep_assets_cpu(
        &self,
        manifest: &AssetManifest,
        consolidation: ConsolidationState,
        replay_batch_asset: Option<&GpuBrainAssetRef>,
        phenotype: &BrainPhenotype,
        live_total_synapse_count: u32,
    ) -> Result<(), GameAppShellError> {
        fail_if!(
            matches!(consolidation, ConsolidationState::Submitted { .. } | ConsolidationState::Completed { .. }),
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        if let Some(asset_ref) = replay_batch_asset {
            let replay: BoundedReplayBatch = self.read_val(manifest, asset_ref)?;
            let g = &phenotype.budgets().global;
            replay.validate_contract(
                g.replay_event_capacity,
                g.replay_eligibility_sample_capacity,
                live_total_synapse_count,
            )?;
            validate_sleep_replay_state(consolidation, &replay)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_sleep_assets(
        &self,
        backend: &mut GpuClosedLoopBackend,
        manifest: &AssetManifest,
        state: &GpuBrainSaveState,
        handle: GpuBrainHandle,
        phenotype: &BrainPhenotype,
        live_total_synapse_count: u32,
        live_recurrent_synapse_count: u32,
        live_decoder_synapse_count: u32,
    ) -> Result<(), GameAppShellError> {
        let replay = match &state.sleep_assets.replay_batch {
            Some(asset_ref) => {
                let replay: BoundedReplayBatch = self.read_val(manifest, asset_ref)?;
                let g = &phenotype.budgets().global;
                replay.validate_contract(
                    g.replay_event_capacity,
                    g.replay_eligibility_sample_capacity,
                    live_total_synapse_count,
                )?;
                validate_sleep_replay_state(state.sleep.consolidation, &replay)?;
                Some(replay)
            }
            None => None,
        };
        if let ConsolidationState::Submitted { request, job_id } = state.sleep.consolidation {
            fail_if!(replay.is_none(), ScaffoldContractError::ConsolidationGenerationMismatch);
            backend.restore_submitted_sleep_job(handle, &request, job_id)?;
        } else if let ConsolidationState::Completed { request, staged } = state.sleep.consolidation {
            let err = || ScaffoldContractError::ConsolidationGenerationMismatch;
            let replay = replay.as_ref().ok_or_else(err)?;
            let lifetime: PortableDualWeightBankV1 =
                self.read_val(manifest, state.sleep_assets.lifetime_staging.as_ref().ok_or_else(err)?)?;
            let fast: PortableDualWeightBankV1 =
                self.read_val(manifest, state.sleep_assets.fast_staging.as_ref().ok_or_else(err)?)?;
            let eligibility: PortableEligibilityBanksV1 =
                self.read_val(manifest, state.sleep_assets.eligibility_staging.as_ref().ok_or_else(err)?)?;
            let journal: PortableReplayJournalV1 =
                self.read_val(manifest, state.sleep_assets.replay_journal_staging.as_ref().ok_or_else(err)?)?;
            validate_staging_assets(
                state,
                phenotype,
                live_total_synapse_count,
                live_recurrent_synapse_count,
                live_decoder_synapse_count,
                &lifetime,
                &fast,
                &eligibility,
                &journal,
                &request,
                &staged,
            )?;
            let physical = decode_physical_replay(&journal)?;
            let parts = GpuCompletedSleepStagingParts::try_from_parts(GpuCompletedSleepStagingInputParts {
                output_weight_generation: lifetime.active_generation,
                output_weight_bank: lifetime.active_bank,
                lifetime_bank_0_bits: lifetime.bank_0_bits,
                lifetime_bank_1_bits: lifetime.bank_1_bits,
                fast_bank_0_bits: fast.bank_0_bits,
                fast_bank_1_bits: fast.bank_1_bits,
                eligibility_reset_generation: eligibility.active_generation,
                output_eligibility_bank: eligibility.active_bank,
                recurrent_eligibility_bank_0_bits: eligibility.recurrent_bank_0_bits,
                recurrent_eligibility_bank_1_bits: eligibility.recurrent_bank_1_bits,
                decoder_eligibility_bank_0_bits: eligibility.decoder_bank_0_bits,
                decoder_eligibility_bank_1_bits: eligibility.decoder_bank_1_bits,
                replay_journal_generation: journal.generation,
                replay_journal_cursor: journal.cursor,
                replay_journal_event_count: journal.event_count,
                replay_events: physical.events,
                replay_spans: physical.spans,
                replay_samples: physical.samples,
            })?;
            backend.restore_completed_sleep_staging(handle, &request, replay, &staged, parts)?;
        }
        Ok(())
    }
}

fn cleanup_failed_restore(
    backend: &mut GpuAuthoritativeSession,
    receipt: &GpuBrainRestoreReceipt,
) -> Result<(), ScaffoldContractError> {
    let discard = receipt
        .pending_eligibility
        .as_ref()
        .map(|p| backend.discard_pending_eligibility(receipt.handle, p.identity()))
        .transpose();
    let remove = backend.remove_brain(receipt.handle);
    discard?;
    remove
}

fn validate_memory_assets(
    state: &GpuBrainSaveState,
    active: &PortableMemoryBankAssetV2,
    staged: Option<&PortableMemoryBankAssetV2>,
) -> Result<(), ScaffoldContractError> {
    active.validate_contract()?;
    if let Some(a) = staged {
        a.validate_contract()?;
        fail_if!(
            (
                a.organism_id_raw,
                a.profile,
                a.capacity,
                a.max_feature_len,
                a.max_match_count,
                a.min_match_score_bits,
                a.empty_confidence_bits
            ) != (
                active.organism_id_raw,
                active.profile,
                active.capacity,
                active.max_feature_len,
                active.max_match_count,
                active.min_match_score_bits,
                active.empty_confidence_bits
            ),
            ScaffoldContractError::InvalidMemoryQuery
        );
    }
    let s = &state.memory.summary;
    let record_count = u32::try_from(active.records.len()).map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
    fail_if!(
        active.organism_id_raw != state.organism_id.raw()
            || active.profile != state.sensor_profile
            || (
                s.organism_id_raw,
                s.profile,
                s.capacity,
                s.record_count,
                s.merge_count,
                s.eviction_count,
                s.active_generation,
                s.active_digest
            ) != (
                active.organism_id_raw,
                active.profile,
                active.capacity,
                record_count,
                active.merge_count,
                active.eviction_count,
                active.generation,
                active.active_bank_digest
            )
            || s.compaction_count != state.memory.compaction.checkpoint.last_committed_cycle_id.unwrap_or(0),
        ScaffoldContractError::InvalidMemoryQuery
    );
    Ok(())
}

fn pending_checkpoint_from_parts(
    p: PendingEligibilityRestoreParts,
) -> Result<PendingEligibilityCheckpoint, ScaffoldContractError> {
    PendingEligibilityCheckpoint::try_new(
        p.dispatch_generation(),
        p.originating_tick(),
        p.frame_digest(),
        p.active_activation_side(),
        p.candidate_index(),
        p.action_id(),
        p.action_family(),
        p.candidate_feature_digest(),
        p.active_eligibility_generation(),
        p.staging_eligibility_generation(),
    )?
    .with_joint_selection(p.joint_selection())
}

fn pending_restore_parts(
    p: PendingEligibilityCheckpoint,
) -> Result<PendingEligibilityRestoreParts, ScaffoldContractError> {
    PendingEligibilityRestoreParts::try_new(
        p.dispatch_generation,
        p.originating_tick,
        p.frame_digest,
        p.active_activation_side,
        p.candidate_index,
        p.action_id,
        p.action_family,
        p.candidate_feature_digest,
        p.active_eligibility_generation,
        p.staging_eligibility_generation,
    )?
    .with_joint_selection(p.joint_selection)
}

fn validate_pending_transaction(
    builder: &ExperiencePatchBuilder,
    handle: GpuBrainHandle,
    pending: PendingEligibilityCheckpoint,
) -> Result<(), ScaffoldContractError> {
    validate_pending_transaction_identity(builder, handle.organism_id(), handle.phenotype_hash(), pending)
}

fn validate_pending_transaction_identity(
    builder: &ExperiencePatchBuilder,
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    pending: PendingEligibilityCheckpoint,
) -> Result<(), ScaffoldContractError> {
    let (pre_action, decision) = builder.pending_decision()?;
    if let Some(joint) = pending.joint_selection {
        joint.validate_decision(decision)?;
    }
    let ev = decision.neural_evidence()?;
    fail_if!(
        pre_action.organism_id != organism_id
            || ev.phenotype_hash != phenotype_hash
            || (
                ev.dispatch_generation,
                ev.frame_digest,
                ev.active_activation_side,
                ev.candidate_index,
                ev.action_id,
                ev.action_family,
                ev.candidate_feature_digest
            ) != (
                pending.dispatch_generation,
                pending.frame_digest,
                pending.active_activation_side,
                pending.candidate_index,
                pending.action_id,
                pending.action_family,
                pending.candidate_feature_digest
            ),
        ScaffoldContractError::LearningEvidenceMismatch
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_shared_bank_assets(
    p_hash: PhenotypeHash,
    plan_digest: [u64; 4],
    total_syn: u32,
    rec_syn: u32,
    dec_syn: u32,
    weight_gen: u64,
    weight_bank: u8,
    elig_bank: u8,
    journal_gen: u64,
    journal_cursor: u32,
    journal_count: u32,
    lifetime: &PortableDualWeightBankV1,
    fast: &PortableDualWeightBankV1,
    eligibility: &PortableEligibilityBanksV1,
    replay: &PortableReplayJournalV1,
) -> Result<(), ScaffoldContractError> {
    lifetime.validate()?;
    fast.validate()?;
    eligibility.validate()?;
    replay.validate()?;
    fail_if!(
        (lifetime.layer_raw, fast.layer_raw) != (GPU_BRAIN_WEIGHT_LAYER_LIFETIME, GPU_BRAIN_WEIGHT_LAYER_FAST)
            || (lifetime.phenotype_hash, lifetime.synapse_count, lifetime.active_generation, lifetime.active_bank)
                != (p_hash, total_syn, weight_gen, weight_bank)
            || (fast.phenotype_hash, fast.synapse_count, fast.active_generation, fast.active_bank)
                != (p_hash, total_syn, weight_gen, weight_bank)
            || (
                eligibility.phenotype_hash,
                eligibility.recurrent_count,
                eligibility.decoder_count,
                eligibility.active_bank
            ) != (p_hash, rec_syn, dec_syn, elig_bank)
            || (
                replay.phenotype_hash,
                replay.replay_capture_plan_digest,
                replay.generation,
                replay.cursor,
                replay.event_count
            ) != (p_hash, plan_digest, journal_gen, journal_cursor, journal_count),
        ScaffoldContractError::ConsolidationGenerationMismatch
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_main_assets(
    state: &GpuBrainSaveState,
    phenotype: &BrainPhenotype,
    live_total: u32,
    live_rec: u32,
    live_dec: u32,
    activation: &PortableActivationBanksV1,
    homeostasis: &PortableNeuronHomeostasisV1,
    lifetime: &PortableDualWeightBankV1,
    fast: &PortableDualWeightBankV1,
    eligibility: &PortableEligibilityBanksV1,
    replay: &PortableReplayJournalV1,
) -> Result<(), ScaffoldContractError> {
    activation.validate()?;
    homeostasis.validate()?;
    validate_shared_bank_assets(
        state.phenotype_hash,
        phenotype.replay_capture_plan().canonical_digest(),
        live_total,
        live_rec,
        live_dec,
        state.active_weight_generation,
        state.active_weight_bank,
        state.active_eligibility_bank,
        state.replay_journal_generation,
        state.replay_journal_cursor,
        state.replay_journal_event_count,
        lifetime,
        fast,
        eligibility,
        replay,
    )?;
    let budget = &phenotype.budgets().global;
    fail_if!(
        (activation.phenotype_hash, activation.neuron_count) != (state.phenotype_hash, phenotype.neuron_count())
            || (homeostasis.phenotype_hash, homeostasis.neuron_count)
                != (state.phenotype_hash, phenotype.neuron_count())
            || (replay.event_capacity, replay.sample_capacity)
                != (budget.replay_event_capacity, budget.replay_eligibility_sample_capacity),
        ScaffoldContractError::ConsolidationGenerationMismatch
    );
    if let Some(p) = state.pending_eligibility {
        fail_if!(
            (
                p.active_activation_side,
                p.dispatch_generation,
                p.active_eligibility_generation,
                p.staging_eligibility_generation
            ) != (
                activation.active_side,
                activation.logical_dispatch_generation,
                eligibility.active_generation,
                eligibility.inactive_generation
            ),
            ScaffoldContractError::LearningEvidenceMismatch
        );
    } else {
        fail_if!(eligibility.inactive_generation != 0, ScaffoldContractError::LearningEvidenceMismatch);
    }
    Ok(())
}

fn validate_runtime_replay_state(
    organism_id: OrganismId,
    state: &PortableRuntimeReplayStateV1,
) -> Result<(), ScaffoldContractError> {
    state.journal.validate()?;
    fail_if!(
        state.schema_version != RUNTIME_REPLAY_STATE_SCHEMA_VERSION
            || state.replay_patches.len() != state.journal.events.len(),
        ScaffoldContractError::MissingPhaseData
    );
    for (ev, patch) in state.journal.events.iter().zip(&state.replay_patches) {
        patch.validate_contract()?;
        let t = patch.prediction_target().ok_or(ScaffoldContractError::MissingPhaseData)?;
        t.validate_contract()?;
        fail_if!(
            patch.header().organism_id != organism_id
                || t.organism_id != organism_id
                || t.experience_sequence != ev.sequence_id
                || t.decision != ev.action_id
                || t.source_digest != ev.frame_digest.0
                || t.world_tick.raw() < ev.originating_tick.raw(),
            ScaffoldContractError::InvalidDecisionEvidence
        );
    }
    Ok(())
}

fn validate_sleep_replay_state(
    state: ConsolidationState,
    replay: &BoundedReplayBatch,
) -> Result<(), ScaffoldContractError> {
    match state {
        ConsolidationState::Pending { replay_digest, replay_event_count, replay_eligibility_sample_count, .. }
            if replay.canonical_digest == replay_digest
                && replay.events.len() as u32 == replay_event_count
                && replay.eligibility_samples.len() as u32 == replay_eligibility_sample_count =>
        {
            Ok(())
        }
        ConsolidationState::Prepared { request }
        | ConsolidationState::Submitted { request, .. }
        | ConsolidationState::Completed { request, .. }
            if replay.canonical_digest == request.replay_digest
                && replay.events.len() <= request.max_replay_events as usize
                && replay.eligibility_samples.len() <= request.max_replay_eligibility_samples as usize =>
        {
            Ok(())
        }
        _ => Err(ScaffoldContractError::ConsolidationGenerationMismatch),
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_staging_assets(
    state: &GpuBrainSaveState,
    phenotype: &BrainPhenotype,
    live_total: u32,
    live_rec: u32,
    live_dec: u32,
    lifetime: &PortableDualWeightBankV1,
    fast: &PortableDualWeightBankV1,
    eligibility: &PortableEligibilityBanksV1,
    journal: &PortableReplayJournalV1,
    request: &alife_core::GpuConsolidationRequest,
    staged: &alife_core::ConsolidationStagedOutput,
) -> Result<(), ScaffoldContractError> {
    validate_shared_bank_assets(
        state.phenotype_hash,
        phenotype.replay_capture_plan().canonical_digest(),
        live_total,
        live_rec,
        live_dec,
        staged.output_generation,
        staged.output_weight_bank,
        staged.output_eligibility_bank,
        staged.replay_journal_generation,
        staged.replay_journal_cursor,
        staged.replay_journal_event_count,
        lifetime,
        fast,
        eligibility,
        journal,
    )?;
    let all_zero = |w: &[u32]| w.iter().all(|&x| x == 0);
    fail_if!(
        eligibility.active_generation != staged.eligibility_reset_generation
            || eligibility.inactive_generation != 0
            || !all_zero(&eligibility.recurrent_bank_0_bits)
            || !all_zero(&eligibility.recurrent_bank_1_bits)
            || !all_zero(&eligibility.decoder_bank_0_bits)
            || !all_zero(&eligibility.decoder_bank_1_bits)
            || !journal.events.is_empty()
            || !journal.eligibility_samples.is_empty()
            || request.expected_output_generation != staged.output_generation,
        ScaffoldContractError::ConsolidationGenerationMismatch
    );
    Ok(())
}

#[test]
fn restore_checks_the_full_inventory_and_rechecks_each_asset_as_read() {
    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
    let (first, a) = store.write_json("first", &11_u32).unwrap();
    let (second, b) = store.write_json("second", &22_u32).unwrap();
    let path = root.path().join(&b.relative_path);
    let mut manifest = AssetManifest::empty();
    manifest.entries = vec![a, b];
    manifest.entries.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
    let session = store.begin_restore(&manifest).unwrap();
    assert_eq!(session.store.read_val::<u32>(session.manifest, &first).unwrap(), 11);
    // Even a same-length, valid JSON substitution must fail after admission.
    alife_storage::write(&path, b"33").unwrap();
    assert!(session.store.read_val::<u32>(session.manifest, &second).is_err());
    assert!(store.begin_restore(&manifest).is_err());
    alife_storage::write(&path, b"22").unwrap();
    assert!(store.begin_restore(&manifest).is_ok());
    let other = alife_storage::TemporaryDirectory::new().unwrap();
    assert!(GpuCheckpointAssetStore::new(other.path()).unwrap().begin_restore(&manifest).is_err());
}

#[test]
fn verify_compiled_phenotype_asset_matches_and_preserves_error_precedence() {
    use alife_core::{BrainGenome, DevelopmentState, NormalizedScalar, SensorProfile};
    use alife_world::persistence::PersistenceError;

    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(51_009, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let inputs =
        PhenotypeCompilerInputs::try_new(genome, &capacity, development, SensorProfile::PrivilegedAffordanceV1)
            .unwrap();
    let phenotype = PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap();
    let canonical_bytes = serde_json::to_vec(&phenotype).unwrap();

    let (valid_ref, valid_entry) = store.write_serialized_json("phenotype", &canonical_bytes).unwrap();
    let mut padded_bytes = canonical_bytes.clone();
    padded_bytes.push(b' ');
    let (padded_ref, padded_entry) = store.write_serialized_json("phenotype-padded", &padded_bytes).unwrap();
    let (corrupt_ref, corrupt_entry) = store.write_serialized_json("phenotype-corrupt", b"{not-json").unwrap();

    let mut manifest = AssetManifest::empty();
    manifest.entries = vec![valid_entry.clone(), padded_entry, corrupt_entry];
    manifest.entries.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
    let session = store.begin_restore(&manifest).unwrap();

    let verified = session
        .verify_compiled_phenotype_asset(&valid_ref, &inputs, &capacity, phenotype.phenotype_hash(), capacity.id())
        .unwrap();
    assert_eq!(verified, phenotype);

    // Canonical byte mismatch (even valid trailing JSON whitespace) must still fail with PhenotypeCompile.
    assert!(matches!(
        session.verify_compiled_phenotype_asset(
            &padded_ref,
            &inputs,
            &capacity,
            phenotype.phenotype_hash(),
            capacity.id(),
        ),
        Err(GameAppShellError::Core(ScaffoldContractError::PhenotypeCompile))
    ));

    // Wrong expected phenotype hash must fail with PhenotypeCompile.
    assert!(matches!(
        session.verify_compiled_phenotype_asset(&valid_ref, &inputs, &capacity, PhenotypeHash([0; 4]), capacity.id()),
        Err(GameAppShellError::Core(ScaffoldContractError::PhenotypeCompile))
    ));

    // Invalid JSON bytes with a matching manifest digest must preserve the Serde error variant.
    assert!(matches!(
        session.verify_compiled_phenotype_asset(
            &corrupt_ref,
            &inputs,
            &capacity,
            phenotype.phenotype_hash(),
            capacity.id(),
        ),
        Err(GameAppShellError::Serde(_))
    ));

    // Post-admission disk tampering must still fail on per-read digest verification.
    let valid_path = root.path().join(&valid_entry.relative_path);
    let mut tampered = canonical_bytes;
    tampered[0] ^= 1;
    alife_storage::write(&valid_path, &tampered).unwrap();
    assert!(matches!(
        session.verify_compiled_phenotype_asset(
            &valid_ref,
            &inputs,
            &capacity,
            phenotype.phenotype_hash(),
            capacity.id(),
        ),
        Err(GameAppShellError::Persistence(PersistenceError::DigestMismatch { .. }))
    ));
}

#[test]
fn batch_post_restore_cpu_validation_preserves_error_order_and_detects_post_admission_tampering() {
    use alife_core::{
        BrainGenome, ConsolidationIntent, ConsolidationJobId, DevelopmentState, GpuConsolidationRequest,
        NormalizedScalar, SensorProfile, SleepReplayJournal, BRAIN_ATP_Q16_MAX,
        GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
    };
    use alife_world::persistence::PersistenceError;

    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(51_011, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let inputs =
        PhenotypeCompilerInputs::try_new(genome, &capacity, development, SensorProfile::PrivilegedAffordanceV1)
            .unwrap();
    let phenotype = PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap();
    let total_synapses = phenotype.budgets().global.total_synapses;
    let journal = SleepReplayJournal::new(phenotype.replay_capture_plan().clone()).unwrap();
    let replay = journal
        .build_bounded_batch(
            phenotype.budgets().global.replay_event_capacity,
            phenotype.budgets().global.replay_eligibility_sample_capacity,
            total_synapses,
        )
        .unwrap();
    let (replay_ref, replay_entry) = store.write_json("sleep-replay", &replay).unwrap();
    let mut manifest = AssetManifest::empty();
    manifest.entries = vec![replay_entry.clone()];
    let session = store.begin_restore(&manifest).unwrap();
    let policy = BrainActivityPolicyV1::production_v1();
    let valid_activity = GpuActivityRestoreInput {
        next_sequence_cursor: 1,
        checkpoint_tick: 10,
        next_completed_gpu_time_ns: 0,
        brain_atp_q16: BRAIN_ATP_Q16_MAX,
        last_world_atp_tick: None,
        record: None,
    };
    let organism_id = OrganismId(1);
    let pending_consolidation = ConsolidationState::Pending {
        intent: ConsolidationIntent { cycle_id: 1 },
        replay_digest: replay.canonical_digest,
        replay_event_count: replay.events.len() as u32,
        replay_eligibility_sample_count: replay.eligibility_samples.len() as u32,
    };

    // Valid awake and Pending states succeed with zero GPU involvement.
    assert!(session
        .validate_batch_post_restore_inputs(
            &policy,
            organism_id,
            phenotype.phenotype_hash(),
            capacity.id(),
            &valid_activity,
            None,
            None,
            ConsolidationState::None,
            None,
            &phenotype,
            total_synapses,
            false,
            false,
        )
        .unwrap()
        .is_none());
    assert!(session
        .validate_batch_post_restore_inputs(
            &policy,
            organism_id,
            phenotype.phenotype_hash(),
            capacity.id(),
            &valid_activity,
            None,
            None,
            pending_consolidation,
            Some(&replay_ref),
            &phenotype,
            total_synapses,
            false,
            false,
        )
        .unwrap()
        .is_none());

    // Activity error precedes shape and sleep errors.
    let mut bad_activity = valid_activity.clone();
    bad_activity.brain_atp_q16 = BRAIN_ATP_Q16_MAX + 1;
    assert!(matches!(
        session.validate_batch_post_restore_inputs(
            &policy,
            organism_id,
            phenotype.phenotype_hash(),
            capacity.id(),
            &bad_activity,
            None,
            None,
            ConsolidationState::None,
            Some(&replay_ref),
            &phenotype,
            total_synapses,
            false,
            true,
        ),
        Err(GameAppShellError::Core(ScaffoldContractError::BrainActivitySequenceMismatch))
    ));

    // Pending-eligibility shape mismatch precedes sleep asset validation.
    assert!(matches!(
        session.validate_batch_post_restore_inputs(
            &policy,
            organism_id,
            phenotype.phenotype_hash(),
            capacity.id(),
            &valid_activity,
            None,
            None,
            ConsolidationState::None,
            Some(&replay_ref),
            &phenotype,
            total_synapses,
            false,
            true,
        ),
        Err(GameAppShellError::Core(ScaffoldContractError::LearningEvidenceMismatch))
    ));

    // Submitted sleep jobs are rejected by the non-staged batch validator.
    let mut request = GpuConsolidationRequest {
        schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
        request_flags: 0,
        cycle_id: 1,
        phenotype_hash: phenotype.phenotype_hash(),
        input_generation: 1,
        expected_output_generation: 2,
        input_digest: [1; 4],
        replay_digest: replay.canonical_digest,
        max_replay_events: phenotype.budgets().global.replay_event_capacity,
        max_replay_eligibility_samples: phenotype.budgets().global.replay_eligibility_sample_capacity,
        request_digest: [0; 4],
    };
    request.request_digest = request.recompute_request_digest().unwrap();
    let submitted = ConsolidationState::Submitted { request, job_id: ConsolidationJobId::try_from_raw(1).unwrap() };
    assert!(matches!(
        session.validate_batch_post_restore_inputs(
            &policy,
            organism_id,
            phenotype.phenotype_hash(),
            capacity.id(),
            &valid_activity,
            None,
            None,
            submitted,
            Some(&replay_ref),
            &phenotype,
            total_synapses,
            false,
            false,
        ),
        Err(GameAppShellError::Core(ScaffoldContractError::ConsolidationGenerationMismatch))
    ));

    // Post-admission disk tampering of the sleep replay asset must still fail digest verification.
    let replay_path = root.path().join(&replay_entry.relative_path);
    let mut tampered = std::fs::read(&replay_path).unwrap();
    tampered[0] ^= 1;
    alife_storage::write(&replay_path, &tampered).unwrap();
    assert!(matches!(
        session.validate_batch_post_restore_inputs(
            &policy,
            organism_id,
            phenotype.phenotype_hash(),
            capacity.id(),
            &valid_activity,
            None,
            None,
            pending_consolidation,
            Some(&replay_ref),
            &phenotype,
            total_synapses,
            false,
            false,
        ),
        Err(GameAppShellError::Persistence(PersistenceError::DigestMismatch { .. }))
    ));
}
