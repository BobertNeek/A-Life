//! Exact portable checkpoint construction and validated GPU restore.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use alife_core::*;
use alife_gpu_backend::*;
use alife_world::persistence::*;
use alife_world::{
    initial_tracked_object_id, TrackedObjectRegistrySaveState, TRACKED_OBJECT_REGISTRY_SAVE_SCHEMA_VERSION,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};

use super::{
    content_store::GpuCheckpointAssetStore,
    phenotype_cache::{serialized_json_equals, Source},
    replay_codec::{decode_physical_replay, encode_portable_replay},
};
use crate::{bail_if, invalid, GameAppShellError, GpuAuthoritativeSession, GpuSessionFailStopCause};

type Res<T> = Result<T, GameAppShellError>;
type Sce = ContractError;

const PENDING_TRANSACTION_SCHEMA_VERSION: u16 = 1;
const RUNTIME_REPLAY_STATE_SCHEMA_VERSION: u16 = 1;
const ERR_CGM: Sce = Sce::ConsolidationGenerationMismatch;
const ERR_OWN: Sce = Sce::BrainOwnershipMismatch;
const ERR_LEARN: Sce = Sce::LearningEvidenceMismatch;
const ERR_UNAVAIL: Sce = Sce::NeuralBackendUnavailable;
const ERR_MEM: Sce = Sce::InvalidMemoryQuery;
const ERR_TOPO: Sce = Sce::InvalidSparseProjectionSchema;
const ERR_PHASE: Sce = Sce::MissingPhaseData;
const ERR_COMPILE: Sce = Sce::PhenotypeCompile;
const ERR_ACT: Sce = Sce::BrainActivitySequenceMismatch;

macro_rules! seal_asset {
    ($expr:expr) => {{
        let mut a = $expr;
        a.canonical_digest = a.recompute_canonical_digest()?;
        a.validate()?;
        a
    }};
}

macro_rules! encode_banks {
    ($p:expr, $t:expr, $s:expr, $w:expr, $e:expr) => {
        encode_bank_assets(
            $p,
            $t,
            $w,
            $e,
            ($s.replay_journal_generation, $s.replay_journal_cursor, $s.replay_journal_event_count),
            [
                $s.lifetime_bank_0_bits,
                $s.lifetime_bank_1_bits,
                $s.fast_bank_0_bits,
                $s.fast_bank_1_bits,
                $s.recurrent_eligibility_bank_0_bits,
                $s.recurrent_eligibility_bank_1_bits,
                $s.decoder_eligibility_bank_0_bits,
                $s.decoder_eligibility_bank_1_bits,
            ],
            PhysicalReplayParts { events: $s.replay_events, spans: $s.replay_spans, samples: $s.replay_samples },
        )
    };
}

macro_rules! with_bank_parts {
    ($ty:ident, $b:expr, $p:expr, { $($extra:tt)* }) => {
        $ty {
            $($extra)*
            lifetime_bank_0_bits: $b.lifetime.bank_0_bits,
            lifetime_bank_1_bits: $b.lifetime.bank_1_bits,
            fast_bank_0_bits: $b.fast.bank_0_bits,
            fast_bank_1_bits: $b.fast.bank_1_bits,
            recurrent_eligibility_bank_0_bits: $b.eligibility.recurrent_bank_0_bits,
            recurrent_eligibility_bank_1_bits: $b.eligibility.recurrent_bank_1_bits,
            decoder_eligibility_bank_0_bits: $b.eligibility.decoder_bank_0_bits,
            decoder_eligibility_bank_1_bits: $b.eligibility.decoder_bank_1_bits,
            replay_journal_generation: $b.replay.generation,
            replay_journal_cursor: $b.replay.cursor,
            replay_journal_event_count: $b.replay.event_count,
            replay_events: $p.events,
            replay_spans: $p.spans,
            replay_samples: $p.samples,
        }
    };
}

fn all_zero(w: &[u32]) -> bool {
    w.iter().all(|&x| x == 0)
}
fn is_staged(c: ConsolidationState) -> bool {
    matches!(c, ConsolidationState::Submitted { .. } | ConsolidationState::Completed { .. })
}

fn validate_nano512_foundation_authority(
    phenotype: &BrainPhenotype,
    inputs: &PhenotypeCompilerInputs,
    exact_receipt: Option<&LegacyNano512CompatibilityReceipt>,
) -> Result<(), Sce> {
    match (phenotype.legacy_foundation_compatibility_abi(), inputs.foundation_weight_application(), exact_receipt) {
        (None, None, None) => Ok(()),
        (Some(_), None, Some(receipt)) => {
            receipt.validate_against(phenotype, &FoundationWeightAsset::builtin_nano512_v1(phenotype.sensor_profile())?)
        }
        (Some(_), Some(FoundationWeightApplication::Nano512FounderOverlayV1 { .. }), None) => {
            FoundationWeightAsset::builtin_nano512_v1(phenotype.sensor_profile())?.validate_against(phenotype)
        }
        _ => Err(ERR_COMPILE),
    }
}

fn validate_retained_patch(
    patch: &ExperiencePatch,
    org: OrganismId,
    profile: SensorProfileIdentity,
    pending: PendingEligibilityCheckpoint,
) -> Result<(), Sce> {
    let pre = patch.pre_action();
    bail_if!(
        pre.organism_id != org
            || patch.header().sensor_profile.identity() != profile
            || pending.originating_tick != pre.tick
            || pending.frame_digest != patch.decision().neural_evidence()?.frame_digest,
        ERR_LEARN
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PortableRuntimeReplayStateV1 {
    schema_version: u16,
    journal: PortableReplayJournalV1,
    replay_patches: Vec<ExperiencePatch>,
}

pub fn current_backend_provenance(
    backend: &GpuClosedLoopBackend,
    capacity: &BrainCapacityClass,
) -> Result<GpuBackendProvenanceSave, GameAppShellError> {
    backend_provenance_from_receipt_and_budget(backend.hardware_receipt(), backend.runtime_budget(), capacity)
}

pub fn backend_provenance_from_receipt_and_budget(
    hardware: &GpuHardwareReceipt,
    budget: &GpuRuntimeBudget,
    capacity: &BrainCapacityClass,
) -> Result<GpuBackendProvenanceSave, GameAppShellError> {
    let api = NeuralGpuBackendApi::try_from_slug(&hardware.backend_api)?;
    let mut parts = hardware.backend_version.split('.');
    let mut next_u16 = || parts.next().and_then(|v| v.parse::<u16>().ok()).ok_or(ERR_UNAVAIL);
    let (major, minor, patch) = (next_u16()?, next_u16()?, next_u16()?);
    bail_if!(parts.next().is_some(), ERR_UNAVAIL);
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
) -> Res<Vec<PortableThrottleCheckpoint>> {
    Ok(snapshot.portable_checkpoint()?.into_iter().collect())
}

fn portable_activity_restore_input(s: &GpuBrainSaveState) -> GpuActivityRestoreInput {
    let tr = &s.throttle_replay;
    GpuActivityRestoreInput {
        next_sequence_cursor: tr.next_sequence_cursor,
        checkpoint_tick: s.checkpoint_tick.raw(),
        next_completed_gpu_time_ns: tr.next_completed_gpu_time_ns,
        brain_atp_q16: tr.brain_atp_q16,
        last_world_atp_tick: tr.last_world_atp_tick,
        record: tr.last_checkpoint.clone(),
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
    pub capacity_class_id: BrainClassId,
    pub backend_provenance: GpuBackendProvenanceSave,
    pub runtime_profile: GpuRuntimeProfile,
    pub activity_policy: BrainActivityPolicyV1,
}

impl GpuExactCheckpointTransactionContextV1 {
    pub fn capture(backend: &GpuClosedLoopBackend, capacity: &BrainCapacityClass) -> Result<Self, GameAppShellError> {
        let (runtime_profile, activity_policy) = (*backend.runtime_profile(), *backend.activity_policy());
        runtime_profile.validate_contract()?;
        activity_policy.validate_contract()?;
        Ok(Self {
            capacity_class_id: capacity.id(),
            backend_provenance: current_backend_provenance(backend, capacity)?,
            runtime_profile,
            activity_policy,
        })
    }
    fn validate_for(&self, capacity: &BrainCapacityClass) -> Res<()> {
        bail_if!(self.capacity_class_id != capacity.id(), ERR_OWN);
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
        bail_if!(
            (state.organism_id, state.checkpoint_tick)
                != (self.save_state.organism_id, self.save_state.checkpoint_tick),
            ERR_OWN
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

pub struct GpuCheckpointRestore<'a> {
    store: &'a GpuCheckpointAssetStore,
    manifest: &'a AssetManifest,
}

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
        &self.closure.tail.phenotype
    }
    pub fn compiler_inputs(&self) -> &PhenotypeCompilerInputs {
        &self.closure.tail.compiler_inputs
    }
    pub fn exact_cognitive_state(&self) -> Option<&ExactCognitiveCheckpointState> {
        self.closure.tail.exact_cognitive_state.as_ref()
    }
    pub fn live_topology_v11(&self) -> Option<&GpuV11Checkpoint> {
        self.closure.live_topology.as_ref().map(|t| &t.v11_checkpoint)
    }
    pub fn memory_latest_durable_sequence_raw(&self) -> u64 {
        self.closure.tail.memory.latest_durable_sequence_raw()
    }
    pub fn has_retained_learning(&self) -> bool {
        self.closure.tail.retained_learning.is_some()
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

struct BankAssets {
    lifetime: PortableDualWeightBankV1,
    fast: PortableDualWeightBankV1,
    eligibility: PortableEligibilityBanksV1,
    replay: PortableReplayJournalV1,
}

struct RestoreTail {
    exact_cognitive_state: Option<ExactCognitiveCheckpointState>,
    phenotype: BrainPhenotype,
    compiler_inputs: PhenotypeCompilerInputs,
    memory: MemorySidecarState,
    topology: TopologySidecar,
    retained_learning: Option<RestoredRetainedLearning>,
    replay_patches: Vec<ExperiencePatch>,
    counts: (u32, u32, u32),
}

impl RestoreTail {
    fn into_restored(
        self,
        state: &GpuBrainSaveState,
        receipt: GpuBrainRestoreReceipt,
        pending_transaction: Option<ExperiencePatchBuilder>,
    ) -> RestoredGpuBrainCheckpoint {
        RestoredGpuBrainCheckpoint {
            receipt,
            phenotype: self.phenotype,
            compiler_inputs: self.compiler_inputs,
            legacy_nano512_compatibility_receipt: state.legacy_nano512_compatibility_receipt.clone(),
            sleep: state.sleep,
            pending_transaction,
            memory: self.memory,
            topology: self.topology,
            tracked_objects: state.tracked_objects.clone(),
            language_grounding: state.language_grounding.clone(),
            life_statistics: state.life_statistics.clone(),
            retained_learning: self.retained_learning,
            exact_cognitive_state: self.exact_cognitive_state,
            replay_patches: self.replay_patches,
        }
    }
}

struct PortableRestoreClosure {
    tail: RestoreTail,
    live_topology: Option<GpuLiveTopologyCheckpointV1>,
    checkpoint: GpuBrainCheckpointSnapshot,
}

#[cfg(feature = "hot-weight-workbench")]
pub struct WorkbenchPortableRestoreClosure {
    pub exact: ExactCognitiveCheckpointState,
    pub phenotype: BrainPhenotype,
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub next_durable_sequence: u64,
}

enum CaptureSource<'a> {
    Live(&'a mut GpuAuthoritativeSession),
    Captured(&'a GpuExactPopulationCaptureRowV1, &'a GpuExactCheckpointTransactionContextV1),
}

enum SleepCaptureSource<'a> {
    Live(&'a mut GpuAuthoritativeSession, GpuBrainHandle),
    Captured(&'a GpuExactPopulationCaptureRowV1, Tick, &'a BrainCapacityClass),
}

fn encode_bank_assets(
    phenotype: &BrainPhenotype,
    topo: &GpuLiveTopologyCheckpointV1,
    (w_gen, w_bank): (u64, u8),
    (e_act, e_inact, e_bank): (u64, u64, u8),
    (r_gen, r_cur, r_cnt): (u64, u32, u32),
    [lt0, lt1, f0, f1, re0, re1, de0, de1]: [Vec<u32>; 8],
    replay: PhysicalReplayParts,
) -> Result<BankAssets, Sce> {
    let p_hash = phenotype.phenotype_hash();
    let dual = |layer_raw, bank_0_bits, bank_1_bits| -> Result<PortableDualWeightBankV1, Sce> {
        Ok(seal_asset!(PortableDualWeightBankV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            layer_raw,
            phenotype_hash: p_hash,
            synapse_count: topo.total_synapse_count,
            active_generation: w_gen,
            active_bank: w_bank,
            bank_0_bits,
            bank_1_bits,
            canonical_digest: [0; 4],
        }))
    };
    Ok(BankAssets {
        lifetime: dual(GPU_BRAIN_WEIGHT_LAYER_LIFETIME, lt0, lt1)?,
        fast: dual(GPU_BRAIN_WEIGHT_LAYER_FAST, f0, f1)?,
        eligibility: seal_asset!(PortableEligibilityBanksV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            phenotype_hash: p_hash,
            recurrent_count: topo.recurrent_synapse_count,
            decoder_count: topo.decoder_synapse_count,
            active_generation: e_act,
            inactive_generation: e_inact,
            active_bank: e_bank,
            recurrent_bank_0_bits: re0,
            recurrent_bank_1_bits: re1,
            decoder_bank_0_bits: de0,
            decoder_bank_1_bits: de1,
            canonical_digest: [0; 4],
        }),
        replay: encode_portable_replay(
            p_hash,
            phenotype.replay_capture_plan().canonical_digest(),
            r_gen,
            r_cur,
            r_cnt,
            &replay,
        )?,
    })
}

fn snapshot_and_remove(
    backend: &mut GpuAuthoritativeSession,
    handle: GpuBrainHandle,
    tick: Tick,
) -> Res<GpuBrainCheckpointSnapshot> {
    let snap = backend.snapshot_brain(handle, tick).inspect_err(|_| {
        let _ = backend.remove_brain(handle);
    })?;
    backend.remove_brain(handle)?;
    Ok(snap)
}

impl GpuCheckpointAssetStore {
    fn put_json<T: Serialize>(
        &self,
        kind: &'static str,
        v: &T,
        entries: &mut Vec<AssetManifestEntry>,
    ) -> Res<GpuBrainAssetRef> {
        let (asset, entry) = self.write_json(kind, v)?;
        entries.push(entry);
        Ok(asset)
    }
    fn read_val<T: DeserializeOwned>(&self, manifest: &AssetManifest, asset: &GpuBrainAssetRef) -> Res<T> {
        Ok(self.read_json(manifest, asset)?.0)
    }
    fn read_live_topology(
        &self,
        manifest: &AssetManifest,
        s: &GpuBrainSaveState,
        missing: Sce,
    ) -> Res<GpuLiveTopologyCheckpointV1> {
        let topo: GpuLiveTopologyCheckpointV1 =
            self.read_val(manifest, s.live_structural_topology.as_ref().ok_or(missing)?)?;
        topo.validate_for_capacity(&BrainCapacityClass::production_for_id(s.capacity_class_id)?)?;
        Ok(topo)
    }
    fn read_runtime_replay(
        &self,
        manifest: &AssetManifest,
        asset: &GpuBrainAssetRef,
        organism_id: OrganismId,
    ) -> Res<(PortableReplayJournalV1, Vec<ExperiencePatch>)> {
        let s: PortableRuntimeReplayStateV1 = self.read_val(manifest, asset)?;
        validate_runtime_replay_state(organism_id, &s)?;
        Ok((s.journal, s.replay_patches))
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
        bail_if!(
            source.schema_version != GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION
                || source.organism_id != organism_id
                || source.phenotype_hash != phenotype.phenotype_hash()
                || source.capacity_class_id != phenotype.brain_class_id(),
            ERR_OWN
        );
        BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        let topo = self.read_live_topology(manifest, source, ERR_TOPO)?;
        let eligibility: PortableEligibilityBanksV1 = self.read_val(manifest, &source.eligibility)?;
        let activation: PortableActivationBanksV1 = self.read_val(manifest, &source.activation_state)?;
        eligibility.validate()?;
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
            source.pending_eligibility.map(PendingEligibilityCheckpoint::validated).transpose()?,
            topo.v11_checkpoint,
        )?;
        bail_if!(!compact.matches_published_cut(expected), ERR_CGM);
        let throttle_seq = portable_activity_checkpoint_from_snapshot(activity)?;
        let tr = &source.throttle_replay;
        let saved_seq: Vec<PortableThrottleCheckpoint> = self.read_val(manifest, &tr.sequence_asset)?;
        bail_if!(
            saved_seq != throttle_seq
                || tr.next_sequence_cursor != activity.next_sequence_cursor
                || tr.next_completed_gpu_time_ns != activity.next_completed_gpu_time_ns
                || tr.last_checkpoint.as_ref() != throttle_seq.last(),
            ERR_ACT
        );
        Ok(())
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

    pub fn active_lifetime_bits(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
    ) -> Result<Vec<u32>, GameAppShellError> {
        let bank: PortableDualWeightBankV1 = self.read_val(manifest, &brain.lifetime_weights)?;
        bank.validate()?;
        bail_if!(
            bank.layer_raw != GPU_BRAIN_WEIGHT_LAYER_LIFETIME
                || (bank.active_bank, bank.active_generation, bank.phenotype_hash)
                    != (brain.active_weight_bank, brain.active_weight_generation, brain.phenotype_hash),
            ERR_CGM
        );
        Ok(if bank.active_bank == 0 { bank.bank_0_bits } else { bank.bank_1_bits })
    }

    pub fn promoted_topology(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
    ) -> Result<GpuLiveTopologyCheckpointV1, GameAppShellError> {
        let mut graph = self.read_live_topology(manifest, brain, ERR_PHASE)?;
        bail_if!(graph.phenotype_hash != brain.phenotype_hash, ERR_COMPILE);
        let st = &mut graph.v11_checkpoint;
        st.structural = st.structural.for_promoted_founder();
        st.work = Default::default();
        st.vnext_kv_scratchpad.fill(0.0);
        Ok(graph)
    }

    pub fn validate_promoted_banks(
        &self,
        manifest: &AssetManifest,
        brain: &GpuBrainSaveState,
        learned: &DurableFounderCognitiveState,
    ) -> Result<(), GameAppShellError> {
        let graph = self.read_live_topology(manifest, brain, ERR_PHASE)?;
        let st = &graph.v11_checkpoint;
        let lifetime: PortableDualWeightBankV1 = self.read_val(manifest, &brain.lifetime_weights)?;
        let fast: PortableDualWeightBankV1 = self.read_val(manifest, &brain.fast_weights)?;
        let elig: PortableEligibilityBanksV1 = self.read_val(manifest, &brain.eligibility)?;
        let act: PortableActivationBanksV1 = self.read_val(manifest, &brain.activation_state)?;
        lifetime.validate()?;
        fast.validate()?;
        elig.validate()?;
        act.validate()?;
        let zero_banks = [
            &fast.bank_0_bits,
            &fast.bank_1_bits,
            &elig.recurrent_bank_0_bits,
            &elig.recurrent_bank_1_bits,
            &elig.decoder_bank_0_bits,
            &elig.decoder_bank_1_bits,
            &act.activation_a_bits,
            &act.activation_b_bits,
        ];
        bail_if!(
            graph.phenotype_hash != brain.phenotype_hash
                || st.dendritic_branches != learned.dendritic_branches
                || st.structural != learned.structural_plasticity
                || st.structural != st.structural.for_promoted_founder()
                || st.work != Default::default()
                || st.vnext_kv_scratchpad.iter().any(|&v| v != 0.0)
                || lifetime.bank_0_bits != lifetime.bank_1_bits
                || lifetime.synapse_count != graph.total_synapse_count
                || zero_banks.into_iter().any(|b| !all_zero(b)),
            ERR_LEARN
        );
        Ok(())
    }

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
        target_organism_id.validate()?;
        bail_if!(target_world_seed == 0 || source_state.organism_id == target_organism_id, ERR_OWN);
        source_state.sleep.validate_contract()?;
        bail_if!(!matches!(source_state.sleep.phase, SleepPhase::Awake | SleepPhase::Waking), ERR_CGM);
        bail_if!(
            source_state.pending_eligibility.is_some()
                || source_state.pending_experience_transaction.is_some()
                || source_state.memory.retained_learning.is_some(),
            ERR_LEARN
        );
        let restored = self.restore_brain(backend, manifest, source_state)?;
        let src = snapshot_and_remove(backend, restored.receipt.handle, source_state.checkpoint_tick)?.into_parts();
        let durable_state = restored
            .exact_cognitive_state
            .as_ref()
            .map(ExactCognitiveCheckpointState::to_durable_founder)
            .transpose()?;
        let (org, profile, seed) = (target_organism_id, source_state.sensor_profile, target_world_seed);
        let memory = restored.memory.for_promoted_founder(org)?;
        let topology = TopologySidecar::new_profiled(org, profile, *restored.topology.config())?;
        let language = LanguageGroundingLedger::default();
        let tracked_objects = TrackedObjectRegistrySaveState {
            schema_version: TRACKED_OBJECT_REGISTRY_SAVE_SCHEMA_VERSION,
            world_seed: seed,
            organism_id: org,
            capacity: restored.tracked_objects.capacity,
            next_id: initial_tracked_object_id(seed, org.raw()),
            records: Vec::new(),
        };
        tracked_objects.validate_contract()?;
        let statistics = PassiveLifeStatistics::new(org, target_tick)?;
        let next_experience_sequence_raw =
            memory.latest_durable_sequence_raw().checked_add(1).ok_or(Sce::ScalarOutOfRange)?.max(1);
        let learned = if src.active_weight_bank == 0 { src.lifetime_bank_0_bits } else { src.lifetime_bank_1_bits };
        let (phenotype, compiler_inputs) = (restored.phenotype, restored.compiler_inputs);
        let fresh_handle = backend.insert_brain(org, phenotype.clone())?;
        let mut fresh = snapshot_and_remove(backend, fresh_handle, target_tick)?.into_parts();
        let graph = self.promoted_topology(manifest, source_state)?;
        let (n, rec, dec) =
            (learned.len(), graph.recurrent_synapse_count as usize, graph.decoder_synapse_count as usize);
        bail_if!(n != graph.total_synapse_count as usize, ERR_CGM);
        (fresh.fast_bank_0_bits, fresh.fast_bank_1_bits) = (vec![0; n], vec![0; n]);
        (fresh.recurrent_eligibility_bank_0_bits, fresh.recurrent_eligibility_bank_1_bits) =
            (vec![0; rec], vec![0; rec]);
        (fresh.decoder_eligibility_bank_0_bits, fresh.decoder_eligibility_bank_1_bits) = (vec![0; dec], vec![0; dec]);
        fresh.lifetime_bank_0_bits.clone_from(&learned);
        fresh.lifetime_bank_1_bits = learned;
        let request = GpuBrainRestoreRequest::try_new(GpuBrainCheckpointSnapshot::try_from_parts(fresh)?)?;
        let target_handle = backend.restore_brain_with_live_topology(org, phenotype.clone(), graph, request)?.handle;
        let sidecars = GpuBrainSidecarCapture {
            sensor_profile: profile,
            memory: &memory,
            topology: &topology,
            tracked_objects,
            language_grounding: &language,
            life_statistics: &statistics,
            legacy_nano512_compatibility_receipt: restored.legacy_nano512_compatibility_receipt.as_ref(),
            retained_learning: None,
        };
        let checkpoint = destination.capture_brain(
            backend,
            target_handle,
            &phenotype,
            &compiler_inputs,
            SleepState::awake_at(target_tick),
            target_tick,
            None,
            sidecars,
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
        let (src, meta) = (Source::Borrowed(phenotype, compiler_inputs), (handle, sleep, checkpoint_tick));
        self.capture_brain_inner(CaptureSource::Live(backend), meta, src, (pending_transaction, &[]), sidecars)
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
        let (src, meta) = (Source::Shared(phenotype, compiler_inputs), (handle, sleep, checkpoint_tick));
        self.capture_brain_inner(
            CaptureSource::Live(backend),
            meta,
            src,
            (pending_transaction, replay_patches),
            sidecars,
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
        let (src, meta) = (Source::Shared(phenotype, compiler_inputs), (handle, sleep, checkpoint_tick));
        self.capture_brain_inner(
            CaptureSource::Captured(captured, context),
            meta,
            src,
            (pending_transaction, replay_patches),
            sidecars,
        )
    }

    fn capture_brain_inner(
        &self,
        mut cap: CaptureSource<'_>,
        (handle, sleep, tick): (GpuBrainHandle, SleepState, Tick),
        source: Source<'_>,
        (pending_tx, replay_patches): (Option<&ExperiencePatchBuilder>, &[ExperiencePatch]),
        sidecars: GpuBrainSidecarCapture<'_>,
    ) -> Res<GpuBrainCheckpointWrite> {
        sleep.validate_contract()?;
        let (phenotype, compiler_inputs) = source.parts();
        let (org, p_hash) = (handle.organism_id(), phenotype.phenotype_hash());
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        let immutable = source.prepare(self, &capacity)?;
        validate_nano512_foundation_authority(
            phenotype,
            compiler_inputs,
            sidecars.legacy_nano512_compatibility_receipt,
        )?;
        bail_if!(
            p_hash != handle.phenotype_hash()
                || handle.class_id() != phenotype.brain_class_id()
                || org.raw() == 0
                || sidecars.sensor_profile.profile()? != phenotype.sensor_profile()
                || sidecars.memory.organism_id() != org
                || sidecars.memory.profile() != sidecars.sensor_profile
                || sidecars.topology.organism_id() != org
                || sidecars.topology.profile() != sidecars.sensor_profile
                || sidecars.tracked_objects.organism_id != org
                || sidecars.life_statistics.organism_id() != org,
            ERR_OWN
        );
        let (topo, snapshot) = match &mut cap {
            CaptureSource::Captured(row, ctx) => {
                ctx.validate_for(&capacity)?;
                let id = row.identity();
                bail_if!(
                    (id.organism_id, id.class_id, id.slot, id.slot_generation, id.phenotype_hash)
                        != (org, handle.class_id(), handle.slot(), handle.generation(), handle.phenotype_hash()),
                    ERR_OWN
                );
                decode_exact_population_capture_row(row, tick, &capacity)?
            }
            CaptureSource::Live(b) => {
                let topo = b.checkpoint_live_topology(handle)?;
                topo.validate_for_capacity(&capacity)?;
                (topo, b.snapshot_brain(handle, tick)?)
            }
        };
        let checkpoint_digest = snapshot.canonical_digest();
        let parts = snapshot.into_parts();
        let pending_checkpoint = parts.pending_eligibility.map(PendingEligibilityCheckpoint::validated).transpose()?;
        sidecars.tracked_objects.validate_contract()?;
        sidecars.language_grounding.validate_contract()?;
        sidecars.life_statistics.validate_contract()?;
        match (pending_checkpoint, pending_tx, sidecars.retained_learning.as_ref()) {
            (None, None, None) => {}
            (Some(pending), Some(builder), None) => {
                validate_pending_transaction_identity(builder, org, handle.phenotype_hash(), pending)?;
            }
            (Some(pending), None, Some(r)) => {
                r.sealed_patch.validate_contract()?;
                bail_if!(
                    !matches!(
                        r.last_error_code,
                        "learning-evidence-mismatch" | "neural-backend-unavailable" | "other-contract-failure"
                    ),
                    ERR_LEARN
                );
                validate_retained_patch(r.sealed_patch, org, sidecars.sensor_profile, pending)?;
            }
            _ => return Err(ERR_LEARN.into()),
        }

        let mut entries = Vec::with_capacity(16);
        let assets = immutable.write(self)?;
        entries.extend([assets.phenotype.1, assets.inputs.1]);
        let live_structural_topology = self.put_json("live-structural-topology", &topo, &mut entries)?;

        let activation = seal_asset!(PortableActivationBanksV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            phenotype_hash: parts.phenotype_hash,
            neuron_count: topo.neuron_count,
            active_side: parts.active_activation_side,
            logical_dispatch_generation: parts.logical_dispatch_generation,
            activation_a_bits: parts.activation_a_bits,
            activation_b_bits: parts.activation_b_bits,
            canonical_digest: [0; 4],
        });
        let homeostasis = seal_asset!(PortableNeuronHomeostasisV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            phenotype_hash: parts.phenotype_hash,
            neuron_count: topo.neuron_count,
            lanes_per_neuron: GPU_BRAIN_HOMEOSTASIS_LANES_PER_NEURON,
            value_bits: parts.neuron_homeostasis_bits,
            canonical_digest: [0; 4],
        });
        let banks = encode_banks!(
            phenotype,
            &topo,
            parts,
            (parts.active_weight_generation, parts.active_weight_bank),
            (parts.active_eligibility_generation, parts.inactive_eligibility_generation, parts.active_eligibility_bank)
        )?;
        let replay = PortableRuntimeReplayStateV1 {
            schema_version: RUNTIME_REPLAY_STATE_SCHEMA_VERSION,
            journal: banks.replay,
            replay_patches: replay_patches.to_vec(),
        };
        validate_runtime_replay_state(org, &replay)?;

        let activation_state = self.put_json("activation", &activation, &mut entries)?;
        let neuron_homeostasis = self.put_json("homeostasis", &homeostasis, &mut entries)?;
        let lifetime_weights = self.put_json("lifetime", &banks.lifetime, &mut entries)?;
        let fast_weights = self.put_json("fast", &banks.fast, &mut entries)?;
        let eligibility = self.put_json("eligibility", &banks.eligibility, &mut entries)?;
        let replay_journal = self.put_json("replay-journal", &replay, &mut entries)?;
        let pending_experience_transaction = pending_tx
            .map(|b| {
                let tx = PendingExperienceTransactionV1 {
                    schema_version: PENDING_TRANSACTION_SCHEMA_VERSION,
                    builder: b.clone(),
                };
                self.put_json("pending-transaction", &tx, &mut entries)
            })
            .transpose()?;
        let active_mem = self.put_json("memory-active", &sidecars.memory.export_active_bank()?, &mut entries)?;
        let staged_mem = sidecars
            .memory
            .export_staged_bank()?
            .as_ref()
            .map(|a| self.put_json("memory-staged", a, &mut entries))
            .transpose()?;
        let retained_learning = match sidecars.retained_learning {
            Some(r) => Some(RetainedLearningRecoverySaveState {
                schema_version: RETAINED_LEARNING_RECOVERY_SAVE_SCHEMA_VERSION,
                organism_id_raw: org.raw(),
                pending: pending_checkpoint.ok_or(ERR_LEARN)?,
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
        let memory = MemorySidecarSaveState::from_sidecar(sidecars.memory, active_mem, staged_mem, retained_learning)?;
        let portable_topology = sidecars.topology.export_portable()?;
        let topology_asset_ref = self.put_json("topology-sidecar", &portable_topology, &mut entries)?;
        let topology = TopologySidecarSaveSummary::from_asset(&portable_topology, topology_asset_ref)?;

        let (sleep_assets, backend_provenance, runtime_profile, activity_policy, activity_snapshot) = match cap {
            CaptureSource::Captured(row, ctx) => {
                let sa = self.capture_sleep_assets(
                    SleepCaptureSource::Captured(row, tick, &capacity),
                    phenotype,
                    &topo,
                    sleep,
                    &mut entries,
                )?;
                (
                    sa,
                    ctx.backend_provenance.clone(),
                    ctx.runtime_profile,
                    ctx.activity_policy,
                    row.activity_snapshot().clone(),
                )
            }
            CaptureSource::Live(b) => {
                let sa = self.capture_sleep_assets(
                    SleepCaptureSource::Live(&mut *b, handle),
                    phenotype,
                    &topo,
                    sleep,
                    &mut entries,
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
            organism_id: org,
            phenotype_hash: p_hash,
            capacity_class_id: phenotype.brain_class_id(),
            sensor_profile: sidecars.sensor_profile,
            immutable_phenotype: assets.phenotype.0,
            phenotype_compiler_inputs: assets.inputs.0,
            live_structural_topology: Some(live_structural_topology),
            legacy_nano512_compatibility_receipt: sidecars.legacy_nano512_compatibility_receipt.cloned(),
            active_weight_generation: parts.active_weight_generation,
            active_weight_bank: parts.active_weight_bank,
            active_eligibility_bank: parts.active_eligibility_bank,
            learning_transaction_generation: parts.learning_transaction_generation,
            lifetime_weights,
            fast_weights,
            eligibility,
            replay_journal,
            replay_journal_generation: parts.replay_journal_generation,
            replay_journal_cursor: parts.replay_journal_cursor,
            replay_journal_event_count: parts.replay_journal_event_count,
            activation_state,
            neuron_homeostasis,
            checkpoint_tick: tick,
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
        let provenance = validate_restore_inputs(backend.hardware_receipt(), backend.runtime_budget(), state)?;
        let restore = self.begin_restore(manifest)?;
        let closure = restore.prepare_portable_restore_closure(
            state,
            &provenance,
            backend.runtime_profile(),
            backend.activity_policy(),
        )?;
        restore.install_portable_restore_closure(backend, state, closure)
    }

    pub fn begin_restore<'a>(
        &'a self,
        manifest: &'a AssetManifest,
    ) -> Result<GpuCheckpointRestore<'a>, GameAppShellError> {
        manifest.validate_with_root(self.root())?;
        Ok(GpuCheckpointRestore { store: self, manifest })
    }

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
        validate_activity_restore_device_free(
            activity_policy,
            state.organism_id,
            state.capacity_class_id,
            &checked.tail.phenotype,
            &portable_activity_restore_input(state),
        )?;
        GpuBrainRestoreRequest::try_new(checked.checkpoint.clone())?;
        let parts = checked.checkpoint.into_parts();
        let replay = parts.last_learning_replay_key.map_or(0, |k| k.sequence_id.raw());
        let next_durable_sequence =
            checked.tail.memory.latest_durable_sequence_raw().max(replay).checked_add(1).ok_or(ERR_LEARN)?;
        let exact = checked.tail.exact_cognitive_state.ok_or(ERR_PHASE)?;
        bail_if!(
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
            ERR_CGM
        );
        Ok(WorkbenchPortableRestoreClosure {
            exact,
            phenotype: checked.tail.phenotype,
            compiler_inputs: checked.tail.compiler_inputs,
            next_durable_sequence,
        })
    }

    fn capture_sleep_assets(
        &self,
        mut source: SleepCaptureSource<'_>,
        phenotype: &BrainPhenotype,
        topo: &GpuLiveTopologyCheckpointV1,
        sleep: SleepState,
        entries: &mut Vec<AssetManifestEntry>,
    ) -> Res<GpuSleepAssetState> {
        let mut assets = GpuSleepAssetState::default();
        let replay = if !matches!(sleep.consolidation, ConsolidationState::None | ConsolidationState::Committed { .. })
        {
            let replay = match &mut source {
                SleepCaptureSource::Live(b, h) => b.build_sleep_replay_batch(*h)?,
                SleepCaptureSource::Captured(row, tick, cap) => decode_exact_population_sleep_replay(row, *tick, cap)?,
            };
            validate_sleep_replay_state(sleep.consolidation, &replay)?;
            assets.replay_batch = Some(self.put_json("sleep-replay", &replay, entries)?);
            Some(replay)
        } else {
            None
        };
        if let ConsolidationState::Completed { request, staged } = sleep.consolidation {
            let replay = replay.as_ref().ok_or(ERR_CGM)?;
            bail_if!(replay.canonical_digest != request.replay_digest, ERR_CGM);
            let st = match source {
                SleepCaptureSource::Live(b, h) => {
                    b.snapshot_completed_sleep_staging(h, &request, &staged)?.into_parts()
                }
                SleepCaptureSource::Captured(row, tick, cap) => {
                    decode_exact_population_completed_sleep_staging(row, tick, cap, &request, &staged)?.into_parts()
                }
            };
            let banks = encode_banks!(
                phenotype,
                topo,
                st,
                (st.output_weight_generation, st.output_weight_bank),
                (st.eligibility_reset_generation, 0, st.output_eligibility_bank)
            )?;
            assets.lifetime_staging = Some(self.put_json("lifetime-staging", &banks.lifetime, entries)?);
            assets.fast_staging = Some(self.put_json("fast-staging", &banks.fast, entries)?);
            assets.eligibility_staging = Some(self.put_json("eligibility-staging", &banks.eligibility, entries)?);
            assets.replay_journal_staging = Some(self.put_json("replay-staging", &banks.replay, entries)?);
        }
        Ok(assets)
    }

    fn read_validated_sleep_replay(
        &self,
        manifest: &AssetManifest,
        s: &GpuBrainSaveState,
        phenotype: &BrainPhenotype,
        live_total_synapse_count: u32,
    ) -> Res<Option<BoundedReplayBatch>> {
        let Some(asset_ref) = s.sleep_assets.replay_batch.as_ref() else { return Ok(None) };
        let replay: BoundedReplayBatch = self.read_val(manifest, asset_ref)?;
        let g = &phenotype.budgets().global;
        replay.validate_contract(
            g.replay_event_capacity,
            g.replay_eligibility_sample_capacity,
            live_total_synapse_count,
        )?;
        validate_sleep_replay_state(s.sleep.consolidation, &replay)?;
        Ok(Some(replay))
    }

    fn restore_sleep_assets(
        &self,
        backend: &mut GpuClosedLoopBackend,
        manifest: &AssetManifest,
        s: &GpuBrainSaveState,
        handle: GpuBrainHandle,
        phenotype: &BrainPhenotype,
        counts: (u32, u32, u32),
    ) -> Res<()> {
        let replay = self.read_validated_sleep_replay(manifest, s, phenotype, counts.0)?;
        match s.sleep.consolidation {
            ConsolidationState::Submitted { request, job_id } => {
                bail_if!(replay.is_none(), ERR_CGM);
                backend.restore_submitted_sleep_job(handle, &request, job_id)?;
            }
            ConsolidationState::Completed { request, staged } => {
                let replay = replay.as_ref().ok_or(ERR_CGM)?;
                let sa = &s.sleep_assets;
                let banks = BankAssets {
                    lifetime: self.read_val(manifest, sa.lifetime_staging.as_ref().ok_or(ERR_CGM)?)?,
                    fast: self.read_val(manifest, sa.fast_staging.as_ref().ok_or(ERR_CGM)?)?,
                    eligibility: self.read_val(manifest, sa.eligibility_staging.as_ref().ok_or(ERR_CGM)?)?,
                    replay: self.read_val(manifest, sa.replay_journal_staging.as_ref().ok_or(ERR_CGM)?)?,
                };
                validate_shared_bank_assets(
                    s,
                    phenotype,
                    counts,
                    &banks,
                    (staged.output_generation, staged.output_weight_bank),
                    staged.output_eligibility_bank,
                    (staged.replay_journal_generation, staged.replay_journal_cursor, staged.replay_journal_event_count),
                )?;
                let el = &banks.eligibility;
                let elig_banks = [
                    &el.recurrent_bank_0_bits,
                    &el.recurrent_bank_1_bits,
                    &el.decoder_bank_0_bits,
                    &el.decoder_bank_1_bits,
                ];
                bail_if!(
                    el.active_generation != staged.eligibility_reset_generation
                        || el.inactive_generation != 0
                        || elig_banks.into_iter().any(|w| !all_zero(w))
                        || !banks.replay.events.is_empty()
                        || !banks.replay.eligibility_samples.is_empty()
                        || request.expected_output_generation != staged.output_generation,
                    ERR_CGM
                );
                let phys = decode_physical_replay(&banks.replay)?;
                let parts = GpuCompletedSleepStagingParts::try_from_parts(with_bank_parts!(
                    GpuCompletedSleepStagingInputParts,
                    banks,
                    phys,
                    {
                        output_weight_generation: banks.lifetime.active_generation,
                        output_weight_bank: banks.lifetime.active_bank,
                        eligibility_reset_generation: banks.eligibility.active_generation,
                        output_eligibility_bank: banks.eligibility.active_bank,
                    }
                ))?;
                backend.restore_completed_sleep_staging(handle, &request, replay, &staged, parts)?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn prepared_state_digest(state: &GpuBrainSaveState) -> Res<[u64; 4]> {
    let mut builder = CanonicalDigestBuilder::new(b"alife.gpu.prepared-exact-restore-state.v1");
    builder.write_bytes(&serde_json::to_vec(state)?);
    Ok(builder.finish256())
}

fn validate_restore_inputs(
    hardware: &GpuHardwareReceipt,
    budget: &GpuRuntimeBudget,
    state: &GpuBrainSaveState,
) -> Res<GpuBackendProvenanceSave> {
    let capacity = BrainCapacityClass::production_for_id(state.capacity_class_id)?;
    let provenance = backend_provenance_from_receipt_and_budget(hardware, budget, &capacity)?;
    state.validate()?;
    Ok(provenance)
}

impl GpuCheckpointRestore<'_> {
    pub fn prepare_exact_brains_ordered(
        &self,
        backend: &GpuAuthoritativeSession,
        states: &[&GpuBrainSaveState],
    ) -> Vec<Option<Result<PreparedExactBrainRestore, GameAppShellError>>> {
        if states.is_empty() {
            return Vec::new();
        }
        let (hw, budget, profile, policy) = (
            backend.hardware_receipt(),
            backend.runtime_budget(),
            backend.runtime_profile(),
            backend.activity_policy(),
        );
        let prepare_one = |s: &GpuBrainSaveState| -> Res<PreparedExactBrainRestore> {
            bail_if!(s.exact_cognitive_state.is_none(), ERR_PHASE);
            let provenance = validate_restore_inputs(hw, budget, s)?;
            let state_digest = prepared_state_digest(s)?;
            let closure = self.prepare_portable_restore_closure(s, &provenance, profile, policy)?;
            Ok(PreparedExactBrainRestore {
                organism_id: s.organism_id,
                phenotype_hash: s.phenotype_hash,
                checkpoint_tick: s.checkpoint_tick,
                state_digest,
                provenance,
                runtime_profile: *profile,
                activity_policy: *policy,
                store_root: self.store.root().to_path_buf(),
                closure,
            })
        };
        let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8).min(states.len()).max(1);
        let (next, earliest_err) = (AtomicUsize::new(0), AtomicUsize::new(usize::MAX));
        let slots: Vec<Mutex<Option<Res<PreparedExactBrainRestore>>>> =
            (0..states.len()).map(|_| Mutex::new(None)).collect();
        let run = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= states.len() || i >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            let res = prepare_one(states[i]);
            let err = res.is_err();
            *slots[i].lock().expect("prepare exact brain slot mutex poisoned") = Some(res);
            if err {
                earliest_err.fetch_min(i, Ordering::Release);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..workers {
                scope.spawn(run);
            }
            run();
        });
        slots.into_iter().map(|s| s.into_inner().expect("prepare exact brain slot mutex poisoned")).collect()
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
        let err_own = || GameAppShellError::from(ERR_OWN).into();
        if states.len() != prepared.len() {
            return Err(err_own());
        }
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let (mut valid_5a, mut err_5a) = (0usize, None);
        for (&state, item) in states.iter().zip(&prepared) {
            if let Err(e) = self.validate_prepared_exact_brain_binding(backend, state, item).and_then(|()| {
                bail_if!(is_staged(state.sleep.consolidation), ERR_CGM);
                Ok(())
            }) {
                err_5a = Some(e);
                break;
            }
            valid_5a += 1;
        }
        if valid_5a == 0 {
            return Err(err_5a.map_or_else(err_own, E::from));
        }
        let refs: Vec<_> = prepared[..valid_5a].iter().collect();
        let mut precommit_results = parallel_precommit(&refs);
        if precommit_results.len() != valid_5a {
            return Err(err_own());
        }
        let (mut batch_items, mut tails, mut has_pending_elig, mut err_req) =
            (Vec::with_capacity(valid_5a), Vec::with_capacity(valid_5a), Vec::with_capacity(valid_5a), None);
        for (&state, item) in states[..valid_5a].iter().zip(prepared.into_iter().take(valid_5a)) {
            let c = item.closure;
            let pend = c.checkpoint.has_pending_eligibility();
            let request = match GpuBrainRestoreRequest::try_new(c.checkpoint) {
                Ok(r) => r,
                Err(e) => {
                    err_req = Some(GameAppShellError::from(e));
                    break;
                }
            };
            batch_items.push(GpuBrainBatchRestoreItem {
                organism_id: state.organism_id,
                phenotype: c.tail.phenotype.clone(),
                live_topology: c.live_topology,
                request,
            });
            has_pending_elig.push(pend);
            tails.push(c.tail);
        }
        if batch_items.is_empty() {
            return Err(err_req.map_or_else(err_own, E::from));
        }
        let gpu_batch = backend.prepare_brains_restore_batch(batch_items).map_err(GameAppShellError::from)?;
        let valid_5b = gpu_batch.valid_prefix_len();
        let mut validated = Vec::with_capacity(valid_5b);
        for i in 0..valid_5b {
            let (s, tail) = (states[i], &tails[i]);
            validate_activity_restore_device_free(
                backend.activity_policy(),
                s.organism_id,
                s.capacity_class_id,
                &tail.phenotype,
                &portable_activity_restore_input(s),
            )
            .map_err(GameAppShellError::from)?;
            let pending_tx =
                self.read_and_validate_pending_tx(s, tail.retained_learning.is_some(), has_pending_elig[i])?;
            self.store.read_validated_sleep_replay(self.manifest, s, &tail.phenotype, tail.counts.0)?;
            let mut pre = precommit_results[i].take().ok_or_else(err_own)??;
            sequential_precommit(i, &mut pre)?;
            validated.push((pending_tx, pre));
        }
        if gpu_batch.has_error() {
            let (_, e) = gpu_batch.into_first_error().ok_or_else(|| GameAppShellError::from(ERR_UNAVAIL))?;
            return Err(GameAppShellError::from(e).into());
        }
        if let Some(e) = err_req.or(err_5a) {
            return Err(e.into());
        }
        let receipts = backend.commit_prepared_brains_restore_batch(gpu_batch).map_err(GameAppShellError::from)?;
        for (s, receipt) in states.iter().zip(&receipts) {
            if let Err(error) = backend.restore_activity_state(receipt.handle, portable_activity_restore_input(s)) {
                return Err(fail_restore_with_cleanup(backend, &receipts, error).into());
            }
        }
        Ok(states
            .iter()
            .zip(receipts)
            .zip(tails)
            .zip(validated)
            .map(|(((s, r), t), (pt, pre))| (t.into_restored(s, r, pt), pre))
            .collect())
    }

    fn validate_prepared_exact_brain_binding(
        &self,
        backend: &GpuAuthoritativeSession,
        s: &GpuBrainSaveState,
        p: &PreparedExactBrainRestore,
    ) -> Res<()> {
        bail_if!(s.exact_cognitive_state.is_none(), ERR_PHASE);
        let provenance = validate_restore_inputs(backend.hardware_receipt(), backend.runtime_budget(), s)?;
        bail_if!(
            (p.organism_id, p.phenotype_hash, p.checkpoint_tick)
                != (s.organism_id, s.phenotype_hash, s.checkpoint_tick)
                || p.state_digest != prepared_state_digest(s)?
                || p.store_root.as_path() != self.store.root(),
            ERR_OWN
        );
        bail_if!(
            p.provenance != provenance
                || p.runtime_profile != *backend.runtime_profile()
                || p.activity_policy != *backend.activity_policy(),
            ERR_UNAVAIL
        );
        s.validate_asset_manifest(self.manifest)?;
        Ok(())
    }

    fn read_and_validate_pending_tx(
        &self,
        s: &GpuBrainSaveState,
        has_retained: bool,
        has_elig: bool,
    ) -> Res<Option<ExperiencePatchBuilder>> {
        let pending_tx = match &s.pending_experience_transaction {
            Some(asset_ref) => {
                let pending: PendingExperienceTransactionV1 = self.store.read_val(self.manifest, asset_ref)?;
                bail_if!(pending.schema_version != PENDING_TRANSACTION_SCHEMA_VERSION, ERR_LEARN);
                let saved = s.pending_eligibility.ok_or(ERR_LEARN)?;
                validate_pending_transaction_identity(&pending.builder, s.organism_id, s.phenotype_hash, saved)?;
                Some(pending.builder)
            }
            None => None,
        };
        let shape_ok = if has_retained { pending_tx.is_none() && has_elig } else { pending_tx.is_some() == has_elig };
        bail_if!(!shape_ok, ERR_LEARN);
        Ok(pending_tx)
    }

    fn install_portable_restore_closure(
        &self,
        backend: &mut GpuAuthoritativeSession,
        s: &GpuBrainSaveState,
        c: PortableRestoreClosure,
    ) -> Res<RestoredGpuBrainCheckpoint> {
        let request = GpuBrainRestoreRequest::try_new(c.checkpoint)?;
        let receipt = match c.live_topology {
            Some(topo) => {
                backend.restore_brain_with_live_topology(s.organism_id, c.tail.phenotype.clone(), topo, request)?
            }
            None => backend.restore_brain(s.organism_id, c.tail.phenotype.clone(), request)?,
        };
        let (has_ret, has_elig, m) =
            (c.tail.retained_learning.is_some(), receipt.pending_eligibility.is_some(), self.manifest);
        let post = (|| -> Res<Option<ExperiencePatchBuilder>> {
            backend.restore_activity_state(receipt.handle, portable_activity_restore_input(s))?;
            let pt = self.read_and_validate_pending_tx(s, has_ret, has_elig)?;
            self.store.restore_sleep_assets(backend, m, s, receipt.handle, &c.tail.phenotype, c.tail.counts)?;
            Ok(pt)
        })();
        match post {
            Ok(pt) => Ok(c.tail.into_restored(s, receipt, pt)),
            Err(error) => Err(fail_restore_with_cleanup(backend, &[receipt], error)),
        }
    }

    fn prepare_portable_restore_closure(
        &self,
        s: &GpuBrainSaveState,
        current_provenance: &GpuBackendProvenanceSave,
        runtime_profile: &GpuRuntimeProfile,
        activity_policy: &BrainActivityPolicyV1,
    ) -> Res<PortableRestoreClosure> {
        let Self { store, manifest } = *self;
        s.validate_asset_manifest(manifest)?;
        let exact =
            s.exact_cognitive_state.as_ref().map(|a| store.read_exact_cognitive_state(manifest, a)).transpose()?;
        bail_if!(
            exact
                .as_ref()
                .and_then(|e| e.runtime_cognition.as_ref())
                .and_then(RuntimeCognitionCheckpoint::profile)
                .is_some_and(|p| p != s.sensor_profile),
            ERR_MEM
        );
        bail_if!(
            exact.as_ref().is_some_and(|e| e.organism_id != s.organism_id || e.checkpoint_tick != s.checkpoint_tick),
            ERR_OWN
        );
        let capacity = BrainCapacityClass::production_for_id(s.capacity_class_id)?;
        s.backend_provenance.validate_portable_restore_against(current_provenance)?;
        let saved_policy =
            BrainActivityPolicyV1::for_version_and_digest(s.activity_policy_version, s.activity_policy_digest)
                .map_err(|_| ERR_UNAVAIL)?;
        bail_if!(
            !runtime_profile.accepts_portable_checkpoint_profile(s.runtime_profile_id, s.runtime_profile_digest)?
                || saved_policy.policy_version > activity_policy.policy_version,
            ERR_UNAVAIL
        );
        let throttle_seq: Vec<PortableThrottleCheckpoint> =
            store.read_val(manifest, &s.throttle_replay.sequence_asset)?;
        for cp in &throttle_seq {
            cp.validate()?;
            bail_if!(
                (cp.organism_id_raw, cp.class_id_raw) != (s.organism_id.raw(), s.capacity_class_id.raw())
                    || cp.policy_version > s.activity_policy_version
                    || (cp.policy_version == s.activity_policy_version && cp.policy_digest != s.activity_policy_digest),
                ERR_ACT
            );
        }
        bail_if!(
            !throttle_seq.windows(2).all(|p| p[0].sequence_cursor.checked_add(1) == Some(p[1].sequence_cursor)
                && p[0].policy_version <= p[1].policy_version)
                || throttle_seq.last() != s.throttle_replay.last_checkpoint.as_ref()
                || throttle_seq.is_empty() != s.throttle_replay.last_checkpoint.is_none(),
            ERR_ACT
        );
        let compiler_inputs: PhenotypeCompilerInputs = store.read_val(manifest, &s.phenotype_compiler_inputs)?;
        compiler_inputs.validate_against(&capacity)?;
        let phenotype = self.verify_compiled_phenotype_asset(
            &s.immutable_phenotype,
            &compiler_inputs,
            &capacity,
            s.phenotype_hash,
            s.capacity_class_id,
        )?;
        validate_nano512_foundation_authority(
            &phenotype,
            &compiler_inputs,
            s.legacy_nano512_compatibility_receipt.as_ref(),
        )?;
        bail_if!(
            s.sensor_profile
                != SensorProfileIdentity {
                    profile_id: phenotype.sensor_profile().into(),
                    profile_schema_version: 1,
                    sensory_abi_version: SensoryAbiVersion::CURRENT.raw()
                },
            Sce::SensorProfileMismatch
        );
        let topo = store.read_live_topology(manifest, s, ERR_TOPO)?;
        bail_if!(
            topo.phenotype_hash != phenotype.phenotype_hash()
                || topo.neuron_count != phenotype.neuron_count()
                || exact.as_ref().is_some_and(|e| {
                    e.dendritic_branches != topo.v11_checkpoint.dendritic_branches
                        || e.structural_plasticity != topo.v11_checkpoint.structural
                }),
            ERR_TOPO
        );
        let counts = (topo.total_synapse_count, topo.recurrent_synapse_count, topo.decoder_synapse_count);
        let active_mem: PortableMemoryBankAssetV2 = store.read_val(manifest, &s.memory.compaction.active_bank_asset)?;
        let staged_mem: Option<PortableMemoryBankAssetV2> =
            s.memory.compaction.staged_bank_asset.as_ref().map(|r| store.read_val(manifest, r)).transpose()?;
        validate_memory_assets(s, &active_mem, staged_mem.as_ref())?;
        let memory = MemorySidecarState::restore_portable(
            s.sensor_profile,
            s.memory.compaction.checkpoint,
            active_mem,
            staged_mem,
        )?;
        let portable_topology: PortableTopologySidecarAssetV1 = store.read_val(manifest, &s.topology.summary_asset)?;
        bail_if!(
            TopologySidecarSaveSummary::from_asset(&portable_topology, s.topology.summary_asset.clone())? != s.topology,
            ERR_MEM
        );
        let topology = TopologySidecar::restore_portable(portable_topology)?;

        let retained_learning = match &s.memory.retained_learning {
            Some(r) => {
                let sealed_patch: ExperiencePatch = store.read_val(manifest, &r.sealed_patch_asset)?;
                let neural_receptors: NeuralReceptorFrame = store.read_val(manifest, &r.neural_receptor_frame_asset)?;
                sealed_patch.validate_contract()?;
                neural_receptors.validate_contract()?;
                bail_if!(s.pending_eligibility != Some(r.pending), ERR_LEARN);
                validate_retained_patch(&sealed_patch, s.organism_id, s.sensor_profile, r.pending)?;
                bail_if!(neural_receptors.source_tick != sealed_patch.pre_action().tick, ERR_LEARN);
                Some(RestoredRetainedLearning {
                    sealed_patch,
                    neural_receptors,
                    attempts: r.attempts,
                    last_error_code: r.last_error_code.clone(),
                })
            }
            None => None,
        };

        let act: PortableActivationBanksV1 = store.read_val(manifest, &s.activation_state)?;
        let homeo: PortableNeuronHomeostasisV1 = store.read_val(manifest, &s.neuron_homeostasis)?;
        let (replay, replay_patches) = store.read_runtime_replay(manifest, &s.replay_journal, s.organism_id)?;
        let banks = BankAssets {
            lifetime: store.read_val(manifest, &s.lifetime_weights)?,
            fast: store.read_val(manifest, &s.fast_weights)?,
            eligibility: store.read_val(manifest, &s.eligibility)?,
            replay,
        };
        act.validate()?;
        homeo.validate()?;
        validate_shared_bank_assets(
            s,
            &phenotype,
            counts,
            &banks,
            (s.active_weight_generation, s.active_weight_bank),
            s.active_eligibility_bank,
            (s.replay_journal_generation, s.replay_journal_cursor, s.replay_journal_event_count),
        )?;
        let (g, n, el) = (&phenotype.budgets().global, phenotype.neuron_count(), &banks.eligibility);
        bail_if!(
            (act.phenotype_hash, act.neuron_count) != (s.phenotype_hash, n)
                || (homeo.phenotype_hash, homeo.neuron_count) != (s.phenotype_hash, n)
                || (banks.replay.event_capacity, banks.replay.sample_capacity)
                    != (g.replay_event_capacity, g.replay_eligibility_sample_capacity),
            ERR_CGM
        );
        if let Some(p) = s.pending_eligibility {
            bail_if!(
                p.active_activation_side != act.active_side
                    || p.dispatch_generation != act.logical_dispatch_generation
                    || p.active_eligibility_generation != el.active_generation
                    || p.staging_eligibility_generation != el.inactive_generation,
                ERR_LEARN
            );
        } else {
            bail_if!(el.inactive_generation != 0, ERR_LEARN);
        }
        let phys = decode_physical_replay(&banks.replay)?;
        let checkpoint = GpuBrainCheckpointSnapshot::try_from_parts(with_bank_parts!(
            GpuBrainCheckpointParts,
            banks,
            phys,
            {
                schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
                organism_id: s.organism_id,
                phenotype_hash: s.phenotype_hash,
                checkpoint_tick: s.checkpoint_tick,
                active_activation_side: act.active_side,
                logical_dispatch_generation: act.logical_dispatch_generation,
                activation_a_bits: act.activation_a_bits,
                activation_b_bits: act.activation_b_bits,
                neuron_homeostasis_bits: homeo.value_bits,
                active_weight_generation: s.active_weight_generation,
                active_weight_bank: s.active_weight_bank,
                active_eligibility_generation: banks.eligibility.active_generation,
                inactive_eligibility_generation: banks.eligibility.inactive_generation,
                active_eligibility_bank: banks.eligibility.active_bank,
                learning_transaction_generation: s.learning_transaction_generation,
                last_learning_replay_key: s.last_learning_replay_key,
                pending_eligibility: s.pending_eligibility.map(PendingEligibilityCheckpoint::validated).transpose()?,
            }
        ))?;
        Ok(PortableRestoreClosure {
            tail: RestoreTail {
                exact_cognitive_state: exact,
                phenotype,
                compiler_inputs,
                memory,
                topology,
                retained_learning,
                replay_patches,
                counts,
            },
            live_topology: Some(topo),
            checkpoint,
        })
    }

    fn verify_compiled_phenotype_asset(
        &self,
        asset_ref: &GpuBrainAssetRef,
        compiler_inputs: &PhenotypeCompilerInputs,
        capacity: &BrainCapacityClass,
        expected_hash: PhenotypeHash,
        expected_class_id: BrainClassId,
    ) -> Res<BrainPhenotype> {
        let bytes = self.store.read_verified_bytes(self.manifest, asset_ref)?;
        let ok_meta = |p: &BrainPhenotype| {
            p.phenotype_hash() == expected_hash
                && p.brain_class_id() == expected_class_id
                && p.compiler_inputs_digest() == compiler_inputs.canonical_digest()
        };
        match PhenotypeCompiler::compile_validated(compiler_inputs, capacity) {
            Ok(r) if ok_meta(&r) && matches!(serialized_json_equals(&r, &bytes), Ok(true)) => Ok(r),
            res => {
                let phenotype: BrainPhenotype = serde_json::from_slice(&bytes)?;
                phenotype.validate_against(capacity)?;
                let r = res?;
                bail_if!(!ok_meta(&phenotype) || r != phenotype || !serialized_json_equals(&r, &bytes)?, ERR_COMPILE);
                Ok(phenotype)
            }
        }
    }
}

fn fail_restore_with_cleanup<E: std::fmt::Display + Into<GameAppShellError>>(
    backend: &mut GpuAuthoritativeSession,
    receipts: &[GpuBrainRestoreReceipt],
    error: E,
) -> GameAppShellError {
    let cleanup = |b: &mut GpuAuthoritativeSession, r: &GpuBrainRestoreReceipt| {
        let discard =
            r.pending_eligibility.as_ref().map(|p| b.discard_pending_eligibility(r.handle, p.identity())).transpose();
        let remove = b.remove_brain(r.handle);
        discard?;
        remove
    };
    if let Some(cleanup_error) = receipts.iter().rev().find_map(|r| cleanup(backend, r).err()) {
        backend.record_contract_failure(&cleanup_error);
        backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
        return invalid(format!("GPU checkpoint restore failed: {error}; cleanup failed: {cleanup_error}"));
    }
    error.into()
}

fn validate_memory_assets(
    state: &GpuBrainSaveState,
    a: &PortableMemoryBankAssetV2,
    staged: Option<&PortableMemoryBankAssetV2>,
) -> Result<(), Sce> {
    a.validate_contract()?;
    if let Some(st) = staged {
        st.validate_contract()?;
        bail_if!(
            st.organism_id_raw != a.organism_id_raw
                || st.profile != a.profile
                || st.capacity != a.capacity
                || st.max_feature_len != a.max_feature_len
                || st.max_match_count != a.max_match_count
                || st.min_match_score_bits != a.min_match_score_bits
                || st.empty_confidence_bits != a.empty_confidence_bits,
            ERR_MEM
        );
    }
    let s = &state.memory.summary;
    let count = u32::try_from(a.records.len()).map_err(|_| ERR_MEM)?;
    bail_if!(
        a.organism_id_raw != state.organism_id.raw()
            || a.profile != state.sensor_profile
            || s.organism_id_raw != a.organism_id_raw
            || s.profile != a.profile
            || s.capacity != a.capacity
            || s.record_count != count
            || s.merge_count != a.merge_count
            || s.eviction_count != a.eviction_count
            || s.active_generation != a.generation
            || s.active_digest != a.active_bank_digest
            || s.compaction_count != state.memory.compaction.checkpoint.last_committed_cycle_id.unwrap_or(0),
        ERR_MEM
    );
    Ok(())
}

fn validate_pending_transaction_identity(
    builder: &ExperiencePatchBuilder,
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    p: PendingEligibilityCheckpoint,
) -> Result<(), Sce> {
    let (pre_action, decision) = builder.pending_decision()?;
    if let Some(joint) = p.joint_selection {
        joint.validate_decision(decision)?;
    }
    let ev = decision.neural_evidence()?;
    bail_if!(
        pre_action.organism_id != organism_id
            || ev.phenotype_hash != phenotype_hash
            || ev.dispatch_generation != p.dispatch_generation
            || ev.frame_digest != p.frame_digest
            || ev.active_activation_side != p.active_activation_side
            || ev.candidate_index != p.candidate_index
            || ev.action_id != p.action_id
            || ev.action_family != p.action_family
            || ev.candidate_feature_digest != p.candidate_feature_digest,
        ERR_LEARN
    );
    Ok(())
}

fn validate_shared_bank_assets(
    state: &GpuBrainSaveState,
    phenotype: &BrainPhenotype,
    (total, rec, dec): (u32, u32, u32),
    b: &BankAssets,
    (w_gen, w_bank): (u64, u8),
    elig_bank: u8,
    (j_gen, j_cur, j_cnt): (u64, u32, u32),
) -> Result<(), Sce> {
    b.lifetime.validate()?;
    b.fast.validate()?;
    b.eligibility.validate()?;
    b.replay.validate()?;
    let (ph, plan) = (state.phenotype_hash, phenotype.replay_capture_plan().canonical_digest());
    let dual_ok = |d: &PortableDualWeightBankV1, layer| {
        d.layer_raw == layer
            && (d.phenotype_hash, d.synapse_count, d.active_generation, d.active_bank) == (ph, total, w_gen, w_bank)
    };
    let (el, r) = (&b.eligibility, &b.replay);
    bail_if!(
        !dual_ok(&b.lifetime, GPU_BRAIN_WEIGHT_LAYER_LIFETIME)
            || !dual_ok(&b.fast, GPU_BRAIN_WEIGHT_LAYER_FAST)
            || (el.phenotype_hash, el.recurrent_count, el.decoder_count, el.active_bank) != (ph, rec, dec, elig_bank)
            || (r.phenotype_hash, r.replay_capture_plan_digest, r.generation, r.cursor, r.event_count)
                != (ph, plan, j_gen, j_cur, j_cnt),
        ERR_CGM
    );
    Ok(())
}

fn validate_runtime_replay_state(organism_id: OrganismId, state: &PortableRuntimeReplayStateV1) -> Result<(), Sce> {
    state.journal.validate()?;
    bail_if!(
        state.schema_version != RUNTIME_REPLAY_STATE_SCHEMA_VERSION
            || state.replay_patches.len() != state.journal.events.len(),
        ERR_PHASE
    );
    for (ev, patch) in state.journal.events.iter().zip(&state.replay_patches) {
        patch.validate_contract()?;
        let t = patch.prediction_target().ok_or(ERR_PHASE)?;
        t.validate_contract()?;
        bail_if!(
            patch.header().organism_id != organism_id
                || t.organism_id != organism_id
                || t.experience_sequence != ev.sequence_id
                || t.decision != ev.action_id
                || t.source_digest != ev.frame_digest.0
                || t.world_tick.raw() < ev.originating_tick.raw(),
            Sce::InvalidDecisionEvidence
        );
    }
    Ok(())
}

fn validate_sleep_replay_state(state: ConsolidationState, replay: &BoundedReplayBatch) -> Result<(), Sce> {
    use ConsolidationState as Cs;
    let (ev, sam) = (replay.events.len(), replay.eligibility_samples.len());
    let ok = match state {
        Cs::Pending { replay_digest, replay_event_count, replay_eligibility_sample_count, .. } => {
            replay.canonical_digest == replay_digest
                && ev as u32 == replay_event_count
                && sam as u32 == replay_eligibility_sample_count
        }
        Cs::Prepared { request } | Cs::Submitted { request, .. } | Cs::Completed { request, .. } => {
            replay.canonical_digest == request.replay_digest
                && ev <= request.max_replay_events as usize
                && sam <= request.max_replay_eligibility_samples as usize
        }
        _ => false,
    };
    bail_if!(!ok, ERR_CGM);
    Ok(())
}

#[cfg(test)]
fn sorted_manifest(mut entries: Vec<AssetManifestEntry>) -> AssetManifest {
    entries.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
    AssetManifest { entries, ..AssetManifest::empty() }
}

#[test]
fn restore_checks_the_full_inventory_and_rechecks_each_asset_as_read() {
    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
    let (first, a) = store.write_json("first", &11_u32).unwrap();
    let (second, b) = store.write_json("second", &22_u32).unwrap();
    let path = root.path().join(&b.relative_path);
    let manifest = sorted_manifest(vec![a, b]);
    let session = store.begin_restore(&manifest).unwrap();
    assert_eq!(session.store.read_val::<u32>(session.manifest, &first).unwrap(), 11);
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
    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let store = GpuCheckpointAssetStore::new(root.path()).unwrap();
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(51_009, capacity.id());
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let inputs =
        PhenotypeCompilerInputs::try_new(genome, &capacity, dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
    let phenotype = PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap();
    let canonical_bytes = serde_json::to_vec(&phenotype).unwrap();
    let (valid_ref, valid_entry) = store.write_serialized_json("phenotype", &canonical_bytes).unwrap();
    let mut padded_bytes = canonical_bytes.clone();
    padded_bytes.push(b' ');
    let (padded_ref, padded_entry) = store.write_serialized_json("phenotype-padded", &padded_bytes).unwrap();
    let (corrupt_ref, corrupt_entry) = store.write_serialized_json("phenotype-corrupt", b"{not-json").unwrap();
    let manifest = sorted_manifest(vec![valid_entry.clone(), padded_entry, corrupt_entry]);
    let session = store.begin_restore(&manifest).unwrap();
    let verify = |r, h| session.verify_compiled_phenotype_asset(r, &inputs, &capacity, h, capacity.id());
    let hash = phenotype.phenotype_hash();
    assert_eq!(verify(&valid_ref, hash).unwrap(), phenotype);
    assert!(matches!(verify(&padded_ref, hash), Err(GameAppShellError::Core(ERR_COMPILE))));
    assert!(matches!(verify(&valid_ref, PhenotypeHash([0; 4])), Err(GameAppShellError::Core(ERR_COMPILE))));
    assert!(matches!(verify(&corrupt_ref, hash), Err(GameAppShellError::Serde(_))));
    let mut tampered = canonical_bytes;
    tampered[0] ^= 1;
    alife_storage::write(root.path().join(&valid_entry.relative_path), &tampered).unwrap();
    assert!(matches!(
        verify(&valid_ref, hash),
        Err(GameAppShellError::Persistence(PersistenceError::DigestMismatch { .. }))
    ));
}
