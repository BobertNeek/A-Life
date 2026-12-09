//! Opt-in, saved-life calibration and independent GPU evaluation rooms.
pub(crate) mod flat_fixture;
mod patch;
mod protocol;
mod published_rooms;
pub use flat_fixture::FlatFixture;
pub(crate) mod scenario;
mod vnext_ppo;

use crate::foundation_training_cycle::current::{life, read_current_training_checkpoint};
use crate::gpu_live_runtime::{
    workbench::{tick_rooms, validate_workbench_save_envelope, WorkbenchRoom},
    GpuLiveBrainRuntime,
};
use alife_core::{
    validate_n2048_weight_edits, weights_bits_equal, BrainCapacityClass, BrainPhenotype,
    CandidateActionFamilyDto, DecoderHeadDto, DendriticBranchSet, FoundationWeightAsset,
    LobeKindDto, N2048LivePolicyTransition, PhenotypeCompiler, PhenotypeCompilerInputs,
    ProjectionTypeDto, SignPolicyDto, SynapseAddressInfo, SynapseKindDto, SynapseWeightEdit,
    VNextNeuralConfig, WeightEditGuardrails, WeightEditScope,
};
use alife_gpu_backend::{
    GpuBrainHandle, GpuClosedLoopBackend, GpuHardwareReceipt, GpuRuntimeProfile,
    GpuSameSlotHotSnapshot, GpuTypedCutSnapshot, GpuV11SparseEdge, PreselectedGpuAdapter,
    SnapshotCacheBacking, WorkbenchAdapterSelector, WorkbenchGpuError, WorkbenchPlasticity,
    WorkbenchPressureControl, WorkbenchSubmissionTelemetry,
};
use alife_runtime::{GpuCheckpointAssetStore, GpuDurableSaveManifest};
use alife_training::CurrentTrainingCheckpointV1;
pub use patch::{
    ExportCheckpointArgs, ExportCheckpointResult, ExportRecipeResult, HotWeightRecipeV1,
    PatchWeightsArgs, PatchWeightsResult,
};
pub use vnext_ppo::{
    PpoCollectArgs, PpoCollectResult, PpoInitArgs, PpoInitResult, PpoRollbackResult, PpoUpdateArgs,
    PpoUpdateResult,
};
pub use protocol::{run_daemon, run_daemon_with_io};
pub use scenario::{
    MarginMask, MovePropSpec, NavigationTaskSpec, RoomEvaluationOutcome, RoomScenarioSpec,
    ScenarioAssertion, ScenarioSetup, ScenarioSpawnPropSpec, ScheduledUtteranceSpec,
    TerrainRoomSpec, WorldObjectKindDto,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

const MAX_ROOMS: usize = 64;
const MAX_DECISIONS: usize = 1024;
const MAX_CUTS: usize = 128;
const MAX_EDITS: usize = 32_768;
const MAX_CACHE_BYTES: u64 = 2048 * 1024 * 1024;
const DEFAULT_GPU_TIME_NS: u64 = 1_000_000;
type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct Error {
    pub code: &'static str,
    pub message: String,
    pub field: Option<&'static str>,
    pub room_id: Option<String>,
    pub previous_session_recoverable: bool,
}

impl Error {
    fn new(code: &'static str, error: impl std::fmt::Display) -> Self {
        Self {
            code,
            message: error.to_string(),
            field: None,
            room_id: None,
            previous_session_recoverable: false,
        }
    }
    fn request(message: impl std::fmt::Display) -> Self {
        Self::new("invalid_request", message)
    }
    fn source(message: impl std::fmt::Display) -> Self {
        Self::new("invalid_source", message)
    }
    fn room(mut self, id: &str) -> Self {
        self.room_id = Some(id.to_owned());
        self
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::new("io", error)
    }
}

impl From<WorkbenchGpuError> for Error {
    fn from(error: WorkbenchGpuError) -> Self {
        let code = match error {
            WorkbenchGpuError::CapacityExceeded(_) => "capacity",
            WorkbenchGpuError::Recoverable(_) => "invalid_request",
            WorkbenchGpuError::BackendLost(_) => "backend_lost",
        };
        Self::new(code, error)
    }
}

fn room_error(error: Box<dyn std::error::Error>) -> Error {
    match error.downcast::<WorkbenchGpuError>() {
        Ok(gpu) => (*gpu).into(),
        Err(error) => Error::request(error),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct DecimalU64(pub u64);

impl TryFrom<String> for DecimalU64 {
    type Error = &'static str;
    fn try_from(s: String) -> std::result::Result<Self, Self::Error> {
        if s.is_empty()
            || s.len() > 20
            || (s.len() > 1 && s.starts_with('0'))
            || !s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err("expected a canonical unsigned decimal string");
        }
        s.parse()
            .map(Self)
            .map_err(|_| "unsigned decimal string overflows u64")
    }
}

impl From<DecimalU64> for String {
    fn from(value: DecimalU64) -> Self {
        value.0.to_string()
    }
}

#[derive(Debug, Clone)]
pub struct HotWeightWorkbenchConfig {
    pub requested_max_parallel_slots: usize,
    pub max_vram_snapshot_cache_bytes: u64,
    #[cfg(feature = "gpu-tests")]
    pub use_software_vulkan_test_adapter: bool,
    #[cfg(feature = "gpu-tests")]
    pub growth_chunk_slots_override: Option<u16>,
}

impl Default for HotWeightWorkbenchConfig {
    fn default() -> Self {
        Self {
            requested_max_parallel_slots: 32,
            max_vram_snapshot_cache_bytes: MAX_CACHE_BYTES,
            #[cfg(feature = "gpu-tests")]
            use_software_vulkan_test_adapter: false,
            #[cfg(feature = "gpu-tests")]
            growth_chunk_slots_override: None,
        }
    }
}

struct Policy {
    inputs: Arc<PhenotypeCompilerInputs>,
    phenotype: Arc<BrainPhenotype>,
    branches: DendriticBranchSet,
    vnext_config: VNextNeuralConfig,
    vnext_sparse_edges: Vec<GpuV11SparseEdge>,
    edits: Vec<SynapseWeightEdit>,
    scope: WeightEditScope,
    guardrails: WeightEditGuardrails,
}

struct Cut {
    revision: u64,
    policy: Arc<Policy>,
    rooms: Vec<scenario::RoomCut>,
}

struct PinnedCut {
    id: String,
    exact_source_slots: bool,
    policy_uniform: bool,
    policy: Arc<Policy>,
    handles: Vec<GpuBrainHandle>,
    snapshots: Vec<GpuSameSlotHotSnapshot>,
    backing: SnapshotCacheBacking,
}

struct Session {
    source: CurrentTrainingCheckpointV1,
    source_path: PathBuf,
    source_bytes: Vec<u8>,
    source_sha256: String,
    base_room: WorkbenchRoom,
    base_cut: Arc<GpuTypedCutSnapshot>,
    base: Arc<Policy>,
    current: Arc<Policy>,
    addresses: Vec<SynapseAddressInfo>,
    revision: u64,
    selector: WorkbenchAdapterSelector,
    adapter_digest: [u64; 4],
    profile: GpuRuntimeProfile,
    pinned: Option<PinnedCut>,
    backend: Option<GpuClosedLoopBackend>,
    admitted_slots: usize,
    pressure: WorkbenchPressureControl,
    max_cache_bytes: u64,
    cuts: BTreeMap<String, Cut>,
    ppo: Option<vnext_ppo::PpoSessionState>,
}

pub struct HotWeightWorkbench {
    config: HotWeightWorkbenchConfig,
    session: Option<Session>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadCheckpointArgs {
    pub checkpoint_path: PathBuf,
    pub max_parallel_slots: Option<usize>,
    pub max_vram_snapshot_cache_bytes: Option<DecimalU64>,
}

#[derive(Debug, Serialize)]
pub struct LoadCheckpointResult {
    source_sha256: String,
    base_phenotype_hash: String,
    revision: DecimalU64,
    policy_version: DecimalU64,
    organism_id: DecimalU64,
    world_tick: DecimalU64,
    synapse_count: usize,
    branch_count: usize,
    admitted_wave_slots: usize,
    single_resident_logical_heap_bytes: DecimalU64,
    production_logical_heap_capacity_bytes: DecimalU64,
    hardware: GpuHardwareSummary,
}

#[derive(Debug, Serialize)]
struct GpuHardwareSummary {
    schema_version: u16,
    generation: DecimalU64,
    backend_api: String,
    adapter_name: String,
    vendor_id: u32,
    device_id: u32,
    driver_digest_hex: String,
    feature_digest_hex: String,
    limits_digest_hex: String,
    gpu_layout_version: u16,
    backend_version: String,
}

impl From<&GpuHardwareReceipt> for GpuHardwareSummary {
    fn from(h: &GpuHardwareReceipt) -> Self {
        Self {
            schema_version: h.schema_version,
            generation: DecimalU64(h.generation),
            backend_api: h.backend_api.clone(),
            adapter_name: h.adapter_name.clone(),
            vendor_id: h.vendor_id,
            device_id: h.device_id,
            driver_digest_hex: hex_words(h.driver_digest),
            feature_digest_hex: hex_words(h.feature_digest),
            limits_digest_hex: hex_words(h.limits_digest),
            gpu_layout_version: h.gpu_layout_version,
            backend_version: h.backend_version.clone(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct RecoverBackendResult {
    revision: DecimalU64,
    admitted_wave_slots: usize,
    cut_count: usize,
    hardware: GpuHardwareSummary,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListSynapsesArgs {
    pub offset: Option<usize>,
    pub limit: Option<usize>,
    pub kind: Option<SynapseKindDto>,
    pub decoder_head: Option<DecoderHeadDto>,
    pub decoder_family: Option<CandidateActionFamilyDto>,
    pub source_lobe: Option<LobeKindDto>,
    pub target_lobe: Option<LobeKindDto>,
    pub projection_type: Option<ProjectionTypeDto>,
    pub sign_policy: Option<SignPolicyDto>,
    #[serde(default)]
    pub modified_only: bool,
}

#[derive(Debug, Serialize)]
pub struct ListSynapsesResult {
    pub offset: usize,
    pub limit: usize,
    pub total_matching: usize,
    pub rows: Vec<SynapseAddressInfo>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureCutArgs {
    pub cut_id: String,
    pub suite: Vec<RoomScenarioSpec>,
    pub pre_step_ticks: Option<usize>,
    pub pre_step_plasticity: Option<WorkbenchPlasticity>,
    pub controlled_gpu_time_ns: Option<DecimalU64>,
    /// Bind native body chemistry each awake tick instead of continuous-wake recovery.
    #[serde(default)]
    pub biochemical_atp: bool,
}

#[derive(Debug, Serialize)]
pub struct CaptureCutResult {
    pub cut_id: String,
    pub captured_at_revision: DecimalU64,
    pub biochemical_atp: bool,
    pub room_count: usize,
    pub room_ticks: BTreeMap<String, DecimalU64>,
    pub pin_eligible: bool,
    pub published_openings: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluateArgs {
    pub cut_id: String,
    pub room_ids: Option<Vec<String>>,
    pub plasticity_mode: WorkbenchPlasticity,
    pub max_decisions: usize,
    pub max_world_ticks: usize,
    pub controlled_gpu_time_ns: Option<DecimalU64>,
    #[serde(default)]
    pub capture_activations: bool,
    #[serde(default)]
    pub include_decision_traces: bool,
}

#[derive(Debug, Serialize)]
struct ActivationTrace {
    decision_index: usize,
    world_tick: DecimalU64,
    active_activation_side: u8,
    brain_atp_q16: u32,
    microsteps: u8,
    active_weight_bank: u8,
    active_weight_generation: DecimalU64,
    transport_dispatch_generation: DecimalU64,
    activations: Vec<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationCandidateSpec {
    #[serde(default)]
    pub v11_dendritic_branches: Option<DendriticBranchSet>,
    #[serde(default)]
    pub vnext_config: Option<VNextNeuralConfig>,
    #[serde(default)]
    pub v11_sparse_edges: Option<Vec<GpuV11SparseEdge>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluatePopulationArgs {
    pub cut_id: String,
    #[serde(default)]
    pub room_ids: Option<Vec<String>>,
    pub plasticity_mode: WorkbenchPlasticity,
    pub max_decisions: usize,
    pub max_world_ticks: usize,
    pub controlled_gpu_time_ns: Option<DecimalU64>,
    #[serde(default)]
    pub capture_activations: bool,
    #[serde(default)]
    pub include_decision_traces: bool,
    pub candidates: Vec<PopulationCandidateSpec>,
}

#[derive(Debug, Serialize)]
pub struct PopulationCandidateResult {
    pub candidate_index: usize,
    pub all_passed: bool,
    pub passed_count: usize,
    pub total_rooms: usize,
    pub rooms: Vec<scenario::RoomEvaluationOutcome>,
}

#[derive(Debug, Serialize)]
pub struct EvaluatePopulationResult {
    pub cut_id: String,
    pub revision: DecimalU64,
    pub plasticity_mode: WorkbenchPlasticity,
    pub admitted_wave_slots: usize,
    pub wave_count: usize,
    pub candidate_count: usize,
    pub measured_gpu_wall_ns: DecimalU64,
    memory_accounting: MemoryAccounting,
    submission_telemetry: SubmissionTelemetry,
    pub results: Vec<PopulationCandidateResult>,
}

#[derive(Debug, Serialize)]
pub struct EvaluateResult {
    pub cut_id: String,
    pub revision: DecimalU64,
    pub plasticity_mode: WorkbenchPlasticity,
    pub admitted_wave_slots: usize,
    pub wave_count: usize,
    pub pinned_same_slot: bool,
    pub reused_source_slots_across_cuts: bool,
    pub all_passed: bool,
    pub passed_count: usize,
    pub total_rooms: usize,
    pub measured_gpu_wall_ns: DecimalU64,
    memory_accounting: MemoryAccounting,
    submission_telemetry: SubmissionTelemetry,
    pub rooms: Vec<scenario::RoomEvaluationOutcome>,
}

#[derive(Debug, Serialize)]
struct SubmissionTelemetry {
    inference_queue_submits: DecimalU64,
    activation_readback_queue_submits: DecimalU64,
    eligibility_discard_queue_submits: DecimalU64,
    learning_queue_submits: DecimalU64,
    rewind_queue_submits: DecimalU64,
    policy_broadcast_queue_submits: DecimalU64,
}

impl SubmissionTelemetry {
    fn since(after: WorkbenchSubmissionTelemetry, before: WorkbenchSubmissionTelemetry) -> Self {
        Self {
            inference_queue_submits: DecimalU64(
                after
                    .inference_queue_submits
                    .saturating_sub(before.inference_queue_submits),
            ),
            activation_readback_queue_submits: DecimalU64(
                after
                    .activation_readback_queue_submits
                    .saturating_sub(before.activation_readback_queue_submits),
            ),
            eligibility_discard_queue_submits: DecimalU64(
                after
                    .eligibility_discard_queue_submits
                    .saturating_sub(before.eligibility_discard_queue_submits),
            ),
            learning_queue_submits: DecimalU64(
                after
                    .learning_queue_submits
                    .saturating_sub(before.learning_queue_submits),
            ),
            rewind_queue_submits: DecimalU64(
                after
                    .rewind_queue_submits
                    .saturating_sub(before.rewind_queue_submits),
            ),
            policy_broadcast_queue_submits: DecimalU64(
                after
                    .policy_broadcast_queue_submits
                    .saturating_sub(before.policy_broadcast_queue_submits),
            ),
        }
    }
}

#[derive(Debug, Serialize)]
struct MemoryAccounting {
    single_resident_logical_heap_bytes: DecimalU64,
    production_logical_heap_capacity_bytes: DecimalU64,
    admitted_wave_slots: usize,
    active_clone_slots: usize,
    pinned_cut_id: Option<String>,
    cache_backing: Option<SnapshotCacheBacking>,
    vram_snapshot_cache_bytes: DecimalU64,
    max_vram_snapshot_cache_bytes: DecimalU64,
    cut_count: usize,
}

impl HotWeightWorkbench {
    pub fn new(config: HotWeightWorkbenchConfig) -> Self {
        Self {
            config,
            session: None,
        }
    }

    fn session(&self) -> Result<&Session> {
        self.session
            .as_ref()
            .ok_or_else(|| Error::request("load a checkpoint first"))
    }

    fn session_mut(&mut self) -> Result<&mut Session> {
        self.session
            .as_mut()
            .ok_or_else(|| Error::request("load a checkpoint first"))
    }

    pub fn load_checkpoint(&mut self, args: LoadCheckpointArgs) -> Result<LoadCheckpointResult> {
        let target = args
            .max_parallel_slots
            .unwrap_or(self.config.requested_max_parallel_slots);
        let max_cache_bytes = args
            .max_vram_snapshot_cache_bytes
            .map_or(self.config.max_vram_snapshot_cache_bytes, |v| v.0);
        if !(1..=MAX_ROOMS).contains(&target) || max_cache_bytes > MAX_CACHE_BYTES {
            return Err(Error::request(
                "invalid wave size or VRAM snapshot cache limit",
            ));
        }
        let source_path = args.checkpoint_path.canonicalize()?;
        let source = read_current_training_checkpoint(&source_path).map_err(Error::source)?;
        let source_bytes = fs::read(&source_path)?;
        let source_sha256 = source
            .admitted_source_sha256(&source_bytes)
            .map_err(Error::source)?;
        source
            .require_workbench_calibratable()
            .map_err(Error::source)?;
        let sampling = source
            .saved_training_sampling()
            .map_err(Error::source)?
            .filter(|sampling| sampling.counter < u32::MAX)
            .ok_or_else(|| Error::source("saved sampler is missing or exhausted"))?;
        let inputs = source.handoff.compiler_inputs.clone();
        let phenotype = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048())
            .map_err(Error::source)?;
        let weights: Vec<_> = phenotype
            .synapses()
            .iter()
            .map(|row| row.genetic_weight())
            .collect();
        if !weights_bits_equal(&weights, &source.handoff.actor.weights) {
            return Err(Error::source(
                "actor genetic bits differ from the saved compiler",
            ));
        }
        let addresses = phenotype.synapse_address_table().map_err(Error::source)?;
        let temp = TemporaryDirectory::new(&std::env::temp_dir())?;
        life::materialize(
            source
                .life
                .as_ref()
                .ok_or_else(|| Error::source("private life missing"))?,
            &temp.path,
        )
        .map_err(Error::source)?;
        let save_path = temp.path.join("world.json");
        let assets = temp.path.join("world-assets");
        let (durable, loaded) =
            GpuDurableSaveManifest::open_loaded(&save_path, &assets).map_err(Error::source)?;
        validate_workbench_save_envelope(&loaded.save, source.seed).map_err(Error::source)?;
        if !durable
            .load_sleep_transaction_journal(&loaded)
            .map_err(Error::source)?
            .entries
            .is_empty()
        {
            return Err(Error::source("workbench requires an empty sleep journal"));
        }
        let organism = loaded.save.creatures[0].organism_id;
        let production_profile = GpuRuntimeProfile::production_v1();
        let selected = self.preselect(production_profile)?;
        let store = GpuCheckpointAssetStore::new(assets).map_err(Error::source)?;
        let state = loaded.save.creatures[0]
            .gpu_brain
            .as_ref()
            .ok_or_else(|| Error::source("GPU brain missing"))?;
        crate::gpu_live_runtime::workbench::preflight_workbench_restore(
            &store,
            &loaded.save,
            state,
            &selected,
            sampling,
        )
        .map_err(Error::source)?;
        let selector = selected.selector();
        let mut profile = production_profile;
        profile.growth_chunk_slots = target.min(32) as u16;
        profile.max_hot_brains = target.max(32) as u32;
        #[cfg(feature = "gpu-tests")]
        if let Some(chunk) = self.config.growth_chunk_slots_override {
            profile.growth_chunk_slots = chunk;
        }
        let next_adapter = GpuClosedLoopBackend::preselect_matching_adapter(profile, &selector)
            .map_err(Error::source)?;
        let admitted_slots =
            GpuClosedLoopBackend::preflight_workbench_wave_slots(&next_adapter, profile, target)?;

        if let Some(previous) = &mut self.session {
            previous.drop_backend();
        }
        let previous_session_recoverable = self.session.is_some();
        let (session, result) = (|| {
            let import = GpuClosedLoopBackend::new_production_from_preselected_adapter(
                selected,
                production_profile,
            )
            .map_err(|error| Error::new("backend_lost", error))?;
            let adapter_digest = same_adapter_digest(&import)?;
            let mut runtime = GpuLiveBrainRuntime::restore_workbench_audited_continuous_wake(
                import, &temp.path, sampling,
            )
            .map_err(|error| Error::new("backend_lost", error))?;
            let (mut base_room, base_cut) = runtime
                .workbench_import_cut(organism)
                .map_err(|error| Error::new("backend_lost", error))?;
            let pressure = runtime.workbench_pressure(DEFAULT_GPU_TIME_NS);
            drop(runtime);
            let inputs = Arc::new(inputs);
            let phenotype = Arc::new(phenotype);
            let _ = base_room.install_policy_arc(&inputs, &phenotype);
            let base = Arc::new(Policy {
                inputs,
                phenotype,
                branches: base_cut.topology.v11_checkpoint.dendritic_branches.clone(),
                vnext_config: base_cut.topology.v11_checkpoint.vnext_config,
                vnext_sparse_edges: base_cut.topology.v11_checkpoint.vnext_sparse_edges.clone(),
                edits: Vec::new(),
                scope: WeightEditScope::RecurrentAndDecoder,
                guardrails: Default::default(),
            });
            let mut backend =
                GpuClosedLoopBackend::new_workbench_from_preselected_adapter(next_adapter, profile)
                    .map_err(|error| Error::new("backend_lost", error))?;
            check_same_adapter(&backend, adapter_digest)?;
            backend.set_workbench_admitted_wave_slots(admitted_slots)?;
            let result = LoadCheckpointResult {
                source_sha256: source_sha256.clone(),
                base_phenotype_hash: hex_words(base.phenotype.phenotype_hash().0),
                revision: DecimalU64(0),
                policy_version: DecimalU64(source.handoff.policy_version),
                organism_id: DecimalU64(organism.raw()),
                world_tick: DecimalU64(base_room.world.tick().raw()),
                synapse_count: addresses.len(),
                branch_count: base.branches.branches().len(),
                admitted_wave_slots: admitted_slots,
                single_resident_logical_heap_bytes: DecimalU64(pressure.logical_heap_used_bytes),
                production_logical_heap_capacity_bytes: DecimalU64(
                    pressure.logical_heap_capacity_bytes,
                ),
                hardware: backend.hardware_receipt().into(),
            };
            Ok((
                Session {
                    source,
                    source_path,
                    source_bytes,
                    source_sha256,
                    base_room,
                    base_cut: Arc::new(base_cut),
                    base: base.clone(),
                    current: base,
                    addresses,
                    revision: 0,
                    selector,
                    adapter_digest,
                    profile,
                    pinned: None,
                    backend: Some(backend),
                    admitted_slots,
                    pressure,
                    max_cache_bytes,
                    cuts: BTreeMap::new(),
                    ppo: None,
                },
                result,
            ))
        })()
        .map_err(|mut error: Error| {
            error.previous_session_recoverable = previous_session_recoverable;
            error
        })?;
        self.session = Some(session);
        Ok(result)
    }

    fn preselect(&self, profile: GpuRuntimeProfile) -> Result<PreselectedGpuAdapter> {
        #[cfg(feature = "gpu-tests")]
        if self.config.use_software_vulkan_test_adapter {
            return GpuClosedLoopBackend::preselect_software_vulkan_runtime_test_adapter(profile)
                .map_err(Error::source);
        }
        GpuClosedLoopBackend::preselect_required_adapter(profile).map_err(Error::source)
    }

    pub fn recover_backend(&mut self) -> Result<RecoverBackendResult> {
        let session = self.session_mut()?;
        session.reopen_backend()?;
        Ok(RecoverBackendResult {
            revision: DecimalU64(session.revision),
            admitted_wave_slots: session.admitted_slots,
            cut_count: session.cuts.len(),
            hardware: session
                .backend
                .as_ref()
                .expect("reopened")
                .hardware_receipt()
                .into(),
        })
    }

    pub fn clear_cuts(&mut self) -> Result<serde_json::Value> {
        let session = self.session_mut()?;
        session.unpin()?;
        let cleared = session.cuts.len();
        session.cuts.clear();
        Ok(serde_json::json!({ "cleared_cuts": cleared, "cut_count": 0 }))
    }

    pub fn list_synapses(&self, args: ListSynapsesArgs) -> Result<ListSynapsesResult> {
        let session = self.session()?;
        let limit = args.limit.unwrap_or(256);
        let offset = args.offset.unwrap_or(0);
        if !(1..=2048).contains(&limit) {
            return Err(Error::request("limit must be between 1 and 2048"));
        }
        let mut rows = Vec::new();
        let mut total_matching = 0;
        for (row, current) in session
            .addresses
            .iter()
            .zip(session.current.phenotype.synapses())
        {
            let bits = current.genetic_weight().to_bits();
            if args.kind.is_some_and(|v| v != row.kind)
                || args
                    .decoder_head
                    .is_some_and(|v| Some(v) != row.decoder_head)
                || args
                    .decoder_family
                    .is_some_and(|v| Some(v) != row.decoder_family)
                || args.source_lobe.is_some_and(|v| v != row.source_lobe)
                || args.target_lobe.is_some_and(|v| v != row.target_lobe)
                || args
                    .projection_type
                    .is_some_and(|v| v != row.projection_type)
                || args.sign_policy.is_some_and(|v| v != row.sign_policy)
                || (args.modified_only && row.genetic_weight_bits == bits)
            {
                continue;
            }
            if total_matching >= offset && rows.len() < limit {
                rows.push(SynapseAddressInfo {
                    genetic_weight_bits: bits,
                    ..row.clone()
                });
            }
            total_matching += 1;
        }
        Ok(ListSynapsesResult {
            offset,
            limit,
            total_matching,
            rows,
        })
    }

    pub fn capture_cut(&mut self, args: CaptureCutArgs) -> Result<CaptureCutResult> {
        let session = self.session_mut()?;
        let ticks = args.pre_step_ticks.unwrap_or(0);
        if !(1..=128).contains(&args.cut_id.len())
            || session.cuts.contains_key(&args.cut_id)
            || session.cuts.len() >= MAX_CUTS
            || !(1..=MAX_ROOMS).contains(&args.suite.len())
            || ticks > 256
        {
            return Err(Error::request(
                "invalid cut ID, room count, or pre-step count",
            ));
        }
        let mut seen = BTreeSet::new();
        let mut rooms = Vec::new();
        for spec in args.suite {
            if !(1..=128).contains(&spec.room_id.len()) || !seen.insert(spec.room_id.clone()) {
                return Err(Error::request("room IDs must be unique and 1 to 128 bytes")
                    .room(&spec.room_id));
            }
            let mut room = session.base_room.clone();
            room.biochemical_atp = args.biochemical_atp;
            rooms.push(scenario::RoomCut::new(
                spec,
                room,
                session.base_cut.clone(),
                &session.current.phenotype,
                ticks,
            )?);
        }
        let mut cut = Cut {
            revision: session.revision,
            policy: session.current.clone(),
            rooms,
        };
        if ticks > 0 || session.revision != 0 {
            let pressure = session.pressure(args.controlled_gpu_time_ns);
            let base = session.base.clone();
            let current = session.current.clone();
            let slots = session.admitted_slots;
            let revision = session.revision;
            let scratch = if ticks == 0 {
                1
            } else {
                cut.rooms.len().min(slots)
            };
            let can_admit = session
                .backend_mut()?
                .can_admit_workbench_scratch(scratch)
                .map_err(Error::from);
            if !session.track_backend_failure(can_admit)? {
                session.unpin()?;
            }
            let result = (|| {
                let backend = session.backend_mut()?;
                if ticks == 0 {
                    let mut run = cut.rooms[0].run();
                    let handles =
                        admit_wave(backend, std::slice::from_mut(&mut run), &base, &current)?;
                    let result =
                        backend.capture_workbench_typed_cut(handles[0], run.room.world.tick());
                    match result {
                        Ok(snapshot) => {
                            finish_wave(backend, &handles, Ok(()))?;
                            let snapshot = Arc::new(snapshot);
                            for room in &mut cut.rooms {
                                room.install_cut_policy(&current, snapshot.clone())?;
                            }
                            return Ok(());
                        }
                        Err(error) => return finish_wave(backend, &handles, Err(error.into())),
                    }
                }
                for wave in cut.rooms.chunks_mut(slots) {
                    let mut runs: Vec<_> = wave.iter().map(scenario::RoomCut::run).collect();
                    let handles = admit_wave(backend, &mut runs, &base, &current)?;
                    let run = (|| {
                        for _ in 0..ticks {
                            advance_wave(
                                backend,
                                &mut runs,
                                &handles,
                                revision,
                                pressure,
                                args.pre_step_plasticity
                                    .unwrap_or(WorkbenchPlasticity::Active),
                                false,
                                false,
                            )?;
                            if let Some(dead) = runs.iter().find(|r| !r.room.alive()) {
                                return Err(
                                    Error::request("actor died before the cut").room(&dead.id)
                                );
                            }
                        }
                        for ((room, run), &handle) in wave.iter_mut().zip(runs).zip(&handles) {
                            run.validate_teaching(true)?;
                            let snapshot = backend
                                .capture_workbench_typed_cut(handle, run.room.world.tick())?;
                            room.commit_cut(run, Arc::new(snapshot));
                        }
                        Ok(())
                    })();
                    finish_wave(backend, &handles, run)?;
                }
                Ok(())
            })();
            session.track_backend_failure(result)?;
        }
        let result = CaptureCutResult {
            cut_id: args.cut_id.clone(),
            biochemical_atp: args.biochemical_atp,
            captured_at_revision: DecimalU64(cut.revision),
            room_count: cut.rooms.len(),
            room_ticks: cut
                .rooms
                .iter()
                .map(|r| {
                    (
                        r.spec.room_id.clone(),
                        DecimalU64(r.room.world.tick().raw()),
                    )
                })
                .collect(),
            pin_eligible: cut.rooms.len() <= session.admitted_slots,
            published_openings: cut
                .rooms
                .iter()
                .filter_map(|r| r.opening.clone().map(|o| (r.spec.room_id.clone(), o)))
                .collect(),
        };
        session.cuts.insert(args.cut_id, cut);
        Ok(result)
    }

    pub fn evaluate(&mut self, args: EvaluateArgs) -> Result<EvaluateResult> {
        if !(1..=MAX_DECISIONS).contains(&args.max_decisions)
            || !(1..=8192).contains(&args.max_world_ticks)
        {
            return Err(Error::request(
                "decision or world tick limit is out of range",
            ));
        }
        let session = self.session_mut()?;
        let cut = session
            .cuts
            .get(&args.cut_id)
            .ok_or_else(|| Error::request("unknown cut ID"))?;
        let selected: BTreeSet<_> = args.room_ids.iter().flatten().cloned().collect();
        if args
            .room_ids
            .as_ref()
            .is_some_and(|ids| ids.is_empty() || ids.len() != selected.len())
            || selected
                .iter()
                .any(|id| !cut.rooms.iter().any(|room| room.spec.room_id == *id))
        {
            return Err(Error::request(
                "room IDs must identify a unique nonempty subset",
            ));
        }
        let prior = cut.policy.clone();
        let slots = session.admitted_slots;
        let pin_eligible = cut.rooms.len() <= slots;
        let mut runs: Vec<_> = cut
            .rooms
            .iter()
            .filter(|room| {
                pin_eligible || selected.is_empty() || selected.contains(&room.spec.room_id)
            })
            .map(scenario::RoomCut::run)
            .collect();
        // Independent zero-step worlds share precisely the same pre-decision GPU
        // state. Only the host world differs. Lived cuts own distinct snapshots.
        let exact_source_slots =
            cut.revision == 0 && runs.iter().all(|r| Arc::ptr_eq(&r.gpu, &session.base_cut));
        let reused_source_slots_across_cuts = pin_eligible
            && exact_source_slots
            && session.pinned.as_ref().is_some_and(|pin| {
                pin.id != args.cut_id && pin.exact_source_slots && pin.handles.len() >= runs.len()
            });
        let pressure = session.pressure(args.controlled_gpu_time_ns);
        let current = session.current.clone();
        let revision = session.revision;
        let before = session.backend_mut()?.workbench_submission_telemetry();
        let tick_wave = |backend: &mut GpuClosedLoopBackend,
                         wave: &mut [scenario::RoomRun],
                         handles: &[GpuBrainHandle]| {
            for _ in 0..args.max_decisions.min(args.max_world_ticks) {
                if !advance_wave(
                    backend,
                    wave,
                    handles,
                    revision,
                    pressure,
                    args.plasticity_mode,
                    true,
                    args.capture_activations,
                )? {
                    break;
                }
            }
            Ok(())
        };
        if pin_eligible {
            let cache_limit = session.max_cache_bytes;
            if reused_source_slots_across_cuts {
                session.pinned.as_mut().expect("checked source slots").id = args.cut_id.clone();
            }
            if session
                .pinned
                .as_ref()
                .is_none_or(|pin| pin.id != args.cut_id)
            {
                session.unpin()?;
                let result = (|| {
                    let backend = session.backend_mut()?;
                    let handles = admit_wave(backend, &mut runs, &prior, &current)?;
                    match capture_hot_cache(backend, &handles, cache_limit) {
                        Ok((snapshots, backing)) => Ok(PinnedCut {
                            id: args.cut_id.clone(),
                            exact_source_slots,
                            policy_uniform: true,
                            policy: current.clone(),
                            handles,
                            snapshots,
                            backing,
                        }),
                        Err(error) => {
                            finish_wave(backend, &handles, Err(error))?;
                            unreachable!("failed pin")
                        }
                    }
                })();
                session.pinned = Some(session.track_backend_failure(result)?);
            }
            let mut pin = session.pinned.take().expect("cut pinned");
            let positions: Vec<_> = runs
                .iter()
                .enumerate()
                .filter_map(|(i, room)| {
                    (selected.is_empty() || selected.contains(&room.id)).then_some(i)
                })
                .collect();
            let prepared = (|| {
                let backend = session.backend_mut()?;
                if !pin.policy_uniform || !Arc::ptr_eq(&pin.policy, &current) {
                    let transition = calibration_transition(&pin.policy, &current)?;
                    let vnext_changed = !pin.policy_uniform
                        || pin.policy.branches != current.branches
                        || pin.policy.vnext_config != current.vnext_config
                        || pin.policy.vnext_sparse_edges != current.vnext_sparse_edges;
                    let kv_toggled = pin.policy.vnext_config.kv_scratchpad_enabled
                        != current.vnext_config.kv_scratchpad_enabled;
                    if transition.is_none() && !kv_toggled {
                        if vnext_changed {
                            if !pin.policy_uniform {
                                backend.install_workbench_per_group_vnext_policies(&[(
                                    &pin.handles,
                                    &current.branches,
                                    &current.vnext_config,
                                    &current.vnext_sparse_edges,
                                )])?;
                            } else {
                                pin.handles = backend.install_workbench_policy_and_vnext_batch(
                                    &pin.handles,
                                    None,
                                    Some(&current.branches),
                                    Some(&current.vnext_config),
                                    Some(&current.vnext_sparse_edges),
                                )?;
                            }
                            for snap in &mut pin.snapshots {
                                snap.update_v11_policy_in_place(
                                    Some(&current.branches),
                                    Some(&current.vnext_config),
                                    Some(&current.vnext_sparse_edges),
                                )?;
                            }
                        }
                    } else {
                        let snapshots: Vec<_> = pin.snapshots.iter().collect();
                        backend.restore_same_slot_hot_snapshots_batch(&pin.handles, &snapshots)?;
                        if transition.is_some() || vnext_changed {
                            pin.handles = backend.install_workbench_policy_and_vnext_batch(
                                &pin.handles,
                                transition.as_ref(),
                                Some(&current.branches),
                                Some(&current.vnext_config),
                                Some(&current.vnext_sparse_edges),
                            )?;
                            pin.snapshots.clear();
                            (pin.snapshots, pin.backing) =
                                capture_hot_cache(backend, &pin.handles, cache_limit)?;
                        }
                    }
                    pin.policy = current.clone();
                    pin.policy_uniform = true;
                }
                let handles: Vec<_> = positions.iter().map(|&i| pin.handles[i]).collect();
                let snapshots: Vec<_> = positions.iter().map(|&i| &pin.snapshots[i]).collect();
                backend.restore_same_slot_hot_snapshots_batch(&handles, &snapshots)?;
                Ok(handles)
            })();
            let handles = match prepared {
                Ok(handles) => handles,
                Err(error) => {
                    session.pinned = Some(pin);
                    let error = session.track_backend_failure::<()>(Err(error)).unwrap_err();
                    if session
                        .pinned
                        .as_ref()
                        .is_some_and(|pin| pin.snapshots.is_empty())
                    {
                        session.unpin()?;
                    }
                    return Err(error);
                }
            };
            runs.retain(|room| selected.is_empty() || selected.contains(&room.id));
            let result: Result<()> = (|| {
                for run in &mut runs {
                    run.room
                        .install_policy_arc(&current.inputs, &current.phenotype)
                        .map_err(Error::request)?;
                }
                tick_wave(session.backend_mut()?, &mut runs, &handles)
            })();
            match result {
                Ok(()) => {
                    session.pinned = Some(pin);
                }
                Err(error) if error.code == "backend_lost" => {
                    drop(pin);
                    return session.track_backend_failure(Err(error));
                }
                Err(error) => {
                    let PinnedCut {
                        handles, snapshots, ..
                    } = pin;
                    drop(snapshots);
                    let cleanup = session
                        .backend_mut()?
                        .cleanup_failed_workbench_wave(&handles)
                        .map_err(Error::from);
                    session.track_backend_failure(cleanup)?;
                    return Err(error);
                }
            }
        } else {
            session.unpin()?;
            let result = (|| {
                let backend = session.backend_mut()?;
                for wave in runs.chunks_mut(slots) {
                    let handles = admit_wave(backend, wave, &prior, &current)?;
                    let run = tick_wave(backend, wave, &handles);
                    finish_wave(backend, &handles, run)?;
                }
                Ok(())
            })();
            session.track_backend_failure(result)?;
        }
        let outcomes: Vec<_> = runs
            .into_iter()
            .map(|run| run.outcome(args.include_decision_traces, args.capture_activations))
            .collect::<Result<_>>()?;
        let after = session.backend_mut()?.workbench_submission_telemetry();
        let passed_count = outcomes.iter().filter(|room| room.passed).count();
        Ok(EvaluateResult {
            cut_id: args.cut_id,
            revision: DecimalU64(revision),
            plasticity_mode: args.plasticity_mode,
            admitted_wave_slots: slots,
            wave_count: outcomes.len().div_ceil(slots),
            pinned_same_slot: pin_eligible,
            reused_source_slots_across_cuts,
            all_passed: passed_count == outcomes.len(),
            passed_count,
            total_rooms: outcomes.len(),
            rooms: outcomes,
            measured_gpu_wall_ns: DecimalU64(after.gpu_wall_ns.saturating_sub(before.gpu_wall_ns)),
            submission_telemetry: SubmissionTelemetry::since(after, before),
            memory_accounting: session.memory_accounting(),
        })
    }

    /// Evaluates a population of distinct dendritic/vNext policy candidates
    /// against the same cut in mega-batched GPU waves (`K * R <= admitted_slots`),
    /// producing bit-exact outcomes identical to sequential `patch_weights` + `evaluate`.
    pub fn evaluate_population(
        &mut self,
        args: EvaluatePopulationArgs,
    ) -> Result<EvaluatePopulationResult> {
        if !(1..=MAX_DECISIONS).contains(&args.max_decisions)
            || !(1..=8192).contains(&args.max_world_ticks)
        {
            return Err(Error::request(
                "decision or world tick limit is out of range",
            ));
        }
        if args.candidates.is_empty() || args.candidates.len() > 256 {
            return Err(Error::request(
                "population must contain 1..=256 candidates",
            ));
        }
        let session = self.session_mut()?;
        let cut = session
            .cuts
            .get(&args.cut_id)
            .ok_or_else(|| Error::request("unknown cut ID"))?;
        let selected: BTreeSet<_> = args.room_ids.iter().flatten().cloned().collect();
        if args
            .room_ids
            .as_ref()
            .is_some_and(|ids| ids.is_empty() || ids.len() != selected.len())
            || selected
                .iter()
                .any(|id| !cut.rooms.iter().any(|room| room.spec.room_id == *id))
        {
            return Err(Error::request(
                "room IDs must identify a unique nonempty subset",
            ));
        }
        let current = session.current.clone();
        let neuron_count = current.phenotype.neuron_count();
        let branch_cap = usize::from(
            current
                .phenotype
                .cognitive_architecture()
                .dendritic_branch_capacity(),
        );
        let mut validated_candidates = Vec::with_capacity(args.candidates.len());
        for cand in args.candidates {
            let branches = cand
                .v11_dendritic_branches
                .unwrap_or_else(|| current.branches.clone());
            branches
                .validate_for_neuron_count(neuron_count)
                .map_err(Error::request)?;
            if branches.branches().len() > branch_cap {
                return Err(Error::request(
                    "dendritic branches exceed phenotype capacity",
                ));
            }
            let vnext_config = cand.vnext_config.unwrap_or(current.vnext_config);
            vnext_config
                .validate_for_neuron_count(neuron_count)
                .map_err(Error::request)?;
            if vnext_config.kv_scratchpad_enabled != current.vnext_config.kv_scratchpad_enabled {
                return Err(Error::request(
                    "evaluate_population requires uniform kv_scratchpad_enabled",
                ));
            }
            let mut vnext_sparse_edges = cand
                .v11_sparse_edges
                .unwrap_or_else(|| current.vnext_sparse_edges.clone());
            if vnext_sparse_edges.len() > alife_core::MAX_VNEXT_SPARSE_EDGES
                || vnext_sparse_edges.iter().any(|e| {
                    e.source >= neuron_count
                        || e.target >= neuron_count
                        || e.route > u16::MAX as u32
                        || !e.weight.is_finite()
                })
            {
                return Err(Error::request("invalid v11_sparse_edges"));
            }
            vnext_sparse_edges.sort_by_key(|edge| (edge.target, edge.source, edge.route));
            validated_candidates.push((branches, vnext_config, vnext_sparse_edges));
        }

        let template_rooms: Vec<_> = cut
            .rooms
            .iter()
            .filter(|room| selected.is_empty() || selected.contains(&room.spec.room_id))
            .collect();
        let r_count = template_rooms.len();
        if r_count == 0 {
            return Err(Error::request("no rooms selected"));
        }
        let slots = session.admitted_slots;
        let prior = cut.policy.clone();
        let exact_source_slots = cut.revision == 0
            && template_rooms
                .iter()
                .all(|room| Arc::ptr_eq(&room.gpu, &session.base_cut));
        let pressure = session.pressure(args.controlled_gpu_time_ns);
        let revision = session.revision;
        let cache_limit = session.max_cache_bytes;
        let max_steps = args.max_decisions.min(args.max_world_ticks);
        let base_cut = session.base_cut.clone();
        let base_policy = session.base.clone();
        let before = session.backend_mut()?.workbench_submission_telemetry();

        let mut results = Vec::with_capacity(validated_candidates.len());
        let mut wave_count = 0usize;

        if exact_source_slots && r_count <= slots {
            let cands_per_wave = (slots / r_count).max(1);
            let needed_slots = validated_candidates.len().min(cands_per_wave) * r_count;

            // Ensure a reusable pinned pool of >= needed_slots exact base_cut clones.
            let need_repin = session.pinned.as_ref().is_none_or(|pin| {
                !pin.exact_source_slots || pin.handles.len() < needed_slots
            });
            if need_repin {
                session.unpin()?;
                let pool_slots = slots.max(needed_slots);
                let result = (|| {
                    let backend = session.backend_mut()?;
                    let transition = calibration_transition(&base_policy, &current)?;
                    let mut handles = Vec::with_capacity(pool_slots);
                    let admit_res = (|| {
                        for _ in 0..pool_slots {
                            handles.push(backend.restore_workbench_clone_from_typed_cut(&base_cut)?);
                        }
                        if transition.is_some()
                            || base_policy.branches != current.branches
                            || base_policy.vnext_config != current.vnext_config
                            || base_policy.vnext_sparse_edges != current.vnext_sparse_edges
                        {
                            handles = backend.install_workbench_policy_and_vnext_batch(
                                &handles,
                                transition.as_ref(),
                                Some(&current.branches),
                                Some(&current.vnext_config),
                                Some(&current.vnext_sparse_edges),
                            )?;
                        }
                        Ok(())
                    })();
                    if let Err(err) = admit_res {
                        finish_wave(backend, &handles, Err(err))?;
                        unreachable!("failed population pool admit");
                    }
                    match capture_hot_cache(backend, &handles, cache_limit) {
                        Ok((snapshots, backing)) => Ok(PinnedCut {
                            id: args.cut_id.clone(),
                            exact_source_slots: true,
                            policy_uniform: true,
                            policy: current.clone(),
                            handles,
                            snapshots,
                            backing,
                        }),
                        Err(error) => {
                            finish_wave(backend, &handles, Err(error))?;
                            unreachable!("failed population pool pin");
                        }
                    }
                })();
                session.pinned = Some(session.track_backend_failure(result)?);
            }

            let mut pin = session.pinned.take().expect("population pool pinned");
            // If synapse weights or KV mode diverged from pin.policy, sync weights first.
            let sync_res = (|| {
                let backend = session.backend_mut()?;
                let transition = calibration_transition(&pin.policy, &current)?;
                let kv_toggled = pin.policy.vnext_config.kv_scratchpad_enabled
                    != current.vnext_config.kv_scratchpad_enabled;
                if transition.is_some() || kv_toggled {
                    let snapshots: Vec<_> = pin.snapshots.iter().collect();
                    backend.restore_same_slot_hot_snapshots_batch(&pin.handles, &snapshots)?;
                    pin.handles = backend.install_workbench_policy_and_vnext_batch(
                        &pin.handles,
                        transition.as_ref(),
                        Some(&current.branches),
                        Some(&current.vnext_config),
                        Some(&current.vnext_sparse_edges),
                    )?;
                    pin.snapshots.clear();
                    (pin.snapshots, pin.backing) =
                        capture_hot_cache(backend, &pin.handles, cache_limit)?;
                    pin.policy = current.clone();
                    pin.policy_uniform = true;
                }
                Ok(())
            })();
            if let Err(error) = sync_res {
                session.pinned = Some(pin);
                let error = session.track_backend_failure::<()>(Err(error)).unwrap_err();
                if session
                    .pinned
                    .as_ref()
                    .is_some_and(|p| p.snapshots.is_empty())
                {
                    session.unpin()?;
                }
                return Err(error);
            }

            let wave_result: Result<()> = (|| {
                for (wave_idx, chunk) in validated_candidates.chunks(cands_per_wave).enumerate() {
                    wave_count += 1;
                    let k = chunk.len();
                    let n_active = k * r_count;
                    let active_handles = &pin.handles[..n_active];
                    let active_snaps: Vec<_> = pin.snapshots[..n_active].iter().collect();
                    let backend = session.backend_mut()?;
                    backend.restore_same_slot_hot_snapshots_batch(active_handles, &active_snaps)?;
                    let groups: Vec<_> = chunk
                        .iter()
                        .enumerate()
                        .map(|(ci, (branches, cfg, edges))| {
                            (
                                &active_handles[ci * r_count..(ci + 1) * r_count],
                                branches,
                                cfg,
                                edges.as_slice(),
                            )
                        })
                        .collect();
                    backend.install_workbench_per_group_vnext_policies(&groups)?;
                    pin.policy_uniform = false;

                    let cut_rooms = &session
                        .cuts
                        .get(&args.cut_id)
                        .expect("cut validated")
                        .rooms;
                    let mut wave_runs = Vec::with_capacity(n_active);
                    for _ in 0..k {
                        for room in cut_rooms {
                            if selected.is_empty() || selected.contains(&room.spec.room_id) {
                                let mut run = room.run();
                                run.room
                                    .install_policy_arc(&current.inputs, &current.phenotype)
                                    .map_err(Error::request)?;
                                wave_runs.push(run);
                            }
                        }
                    }

                    let backend = session.backend_mut()?;
                    for _ in 0..max_steps {
                        if !advance_wave(
                            backend,
                            &mut wave_runs,
                            active_handles,
                            revision,
                            pressure,
                            args.plasticity_mode,
                            true,
                            args.capture_activations,
                        )? {
                            break;
                        }
                    }

                    let mut all_outcomes = wave_runs
                        .into_iter()
                        .map(|run| {
                            run.outcome(args.include_decision_traces, args.capture_activations)
                        })
                        .collect::<Result<Vec<_>>>()?
                        .into_iter();
                    for ci in 0..k {
                        let cand_rooms: Vec<_> = all_outcomes.by_ref().take(r_count).collect();
                        let passed_count = cand_rooms.iter().filter(|r| r.passed).count();
                        results.push(PopulationCandidateResult {
                            candidate_index: wave_idx * cands_per_wave + ci,
                            all_passed: passed_count == cand_rooms.len(),
                            passed_count,
                            total_rooms: cand_rooms.len(),
                            rooms: cand_rooms,
                        });
                    }
                }
                Ok(())
            })();

            match wave_result {
                Ok(()) => {
                    session.pinned = Some(pin);
                }
                Err(error) if error.code == "backend_lost" => {
                    drop(pin);
                    return session.track_backend_failure(Err(error));
                }
                Err(error) => {
                    let PinnedCut {
                        handles, snapshots, ..
                    } = pin;
                    drop(snapshots);
                    let cleanup = session
                        .backend_mut()?
                        .cleanup_failed_workbench_wave(&handles)
                        .map_err(Error::from);
                    session.track_backend_failure(cleanup)?;
                    return Err(error);
                }
            }
        } else {
            // Non-exact or oversized-cut fallback: evaluate each candidate sequentially.
            session.unpin()?;
            let result = (|| {
                for (cand_idx, (branches, vnext_config, vnext_sparse_edges)) in
                    validated_candidates.into_iter().enumerate()
                {
                    let cand_policy = Policy {
                        inputs: Arc::clone(&current.inputs),
                        phenotype: Arc::clone(&current.phenotype),
                        branches,
                        vnext_config,
                        vnext_sparse_edges,
                        edits: current.edits.clone(),
                        scope: current.scope,
                        guardrails: current.guardrails,
                    };
                    let mut runs: Vec<_> = session
                        .cuts
                        .get(&args.cut_id)
                        .expect("cut validated")
                        .rooms
                        .iter()
                        .filter(|room| selected.is_empty() || selected.contains(&room.spec.room_id))
                        .map(scenario::RoomCut::run)
                        .collect();
                    let backend = session.backend_mut()?;
                    for wave in runs.chunks_mut(slots) {
                        wave_count += 1;
                        let handles = admit_wave(backend, wave, &prior, &cand_policy)?;
                        let run = (|| {
                            for _ in 0..max_steps {
                                if !advance_wave(
                                    backend,
                                    wave,
                                    &handles,
                                    revision,
                                    pressure,
                                    args.plasticity_mode,
                                    true,
                                    args.capture_activations,
                                )? {
                                    break;
                                }
                            }
                            Ok(())
                        })();
                        finish_wave(backend, &handles, run)?;
                    }
                    let cand_rooms = runs
                        .into_iter()
                        .map(|run| {
                            run.outcome(args.include_decision_traces, args.capture_activations)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let passed_count = cand_rooms.iter().filter(|r| r.passed).count();
                    results.push(PopulationCandidateResult {
                        candidate_index: cand_idx,
                        all_passed: passed_count == cand_rooms.len(),
                        passed_count,
                        total_rooms: cand_rooms.len(),
                        rooms: cand_rooms,
                    });
                }
                Ok(())
            })();
            session.track_backend_failure(result)?;
        }

        let after = session.backend_mut()?.workbench_submission_telemetry();
        Ok(EvaluatePopulationResult {
            cut_id: args.cut_id,
            revision: DecimalU64(revision),
            plasticity_mode: args.plasticity_mode,
            admitted_wave_slots: slots,
            wave_count,
            candidate_count: results.len(),
            results,
            measured_gpu_wall_ns: DecimalU64(after.gpu_wall_ns.saturating_sub(before.gpu_wall_ns)),
            submission_telemetry: SubmissionTelemetry::since(after, before),
            memory_accounting: session.memory_accounting(),
        })
    }
}

impl Session {
    fn memory_accounting(&self) -> MemoryAccounting {
        MemoryAccounting {
            single_resident_logical_heap_bytes: DecimalU64(self.pressure.logical_heap_used_bytes),
            production_logical_heap_capacity_bytes: DecimalU64(
                self.pressure.logical_heap_capacity_bytes,
            ),
            admitted_wave_slots: self.admitted_slots,
            active_clone_slots: self.pinned.as_ref().map_or(0, |pin| pin.handles.len()),
            pinned_cut_id: self.pinned.as_ref().map(|pin| pin.id.clone()),
            cache_backing: self.pinned.as_ref().map(|pin| pin.backing),
            vram_snapshot_cache_bytes: DecimalU64(
                self.backend
                    .as_ref()
                    .map_or(0, GpuClosedLoopBackend::workbench_vram_cache_bytes),
            ),
            max_vram_snapshot_cache_bytes: DecimalU64(self.max_cache_bytes),
            cut_count: self.cuts.len(),
        }
    }

    fn unpin(&mut self) -> Result<()> {
        if let Some(PinnedCut {
            snapshots, handles, ..
        }) = self.pinned.take()
        {
            drop(snapshots);
            let result = self
                .backend_mut()?
                .remove_workbench_clones_batch(&handles)
                .map_err(Error::from);
            self.track_backend_failure(result)?;
        }
        Ok(())
    }

    fn drop_backend(&mut self) {
        self.pinned.take();
        self.backend.take();
    }

    fn pressure(&self, time: Option<DecimalU64>) -> WorkbenchPressureControl {
        WorkbenchPressureControl {
            completed_gpu_time_ns: time.map_or(DEFAULT_GPU_TIME_NS, |v| v.0),
            ..self.pressure
        }
    }

    fn backend_mut(&mut self) -> Result<&mut GpuClosedLoopBackend> {
        self.backend.as_mut().ok_or_else(|| {
            let mut error = Error::new(
                "backend_lost",
                "recover the GPU backend before running a room",
            );
            error.previous_session_recoverable = true;
            error
        })
    }

    fn track_backend_failure<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|mut error| {
            if error.code == "backend_lost" {
                self.drop_backend();
                error.previous_session_recoverable = true;
            }
            error
        })
    }

    fn reopen_backend(&mut self) -> Result<()> {
        self.drop_backend();
        let result = (|| {
            let selected =
                GpuClosedLoopBackend::preselect_matching_adapter(self.profile, &self.selector)
                    .map_err(|error| Error::new("backend_lost", error))?;
            let mut backend = GpuClosedLoopBackend::new_workbench_from_preselected_adapter(
                selected,
                self.profile,
            )
            .map_err(|error| Error::new("backend_lost", error))?;
            check_same_adapter(&backend, self.adapter_digest)?;
            backend.set_workbench_admitted_wave_slots(self.admitted_slots)?;
            Ok(backend)
        })();
        self.backend = Some(self.track_backend_failure(result)?);
        Ok(())
    }
}

fn capture_hot_cache(
    backend: &mut GpuClosedLoopBackend,
    handles: &[GpuBrainHandle],
    cap: u64,
) -> Result<(Vec<GpuSameSlotHotSnapshot>, SnapshotCacheBacking)> {
    let preferred = SnapshotCacheBacking::Vram;
    match backend.capture_same_slot_hot_snapshots_batch(handles, preferred, cap) {
        Ok(snapshots) => Ok((snapshots, preferred)),
        Err(WorkbenchGpuError::CapacityExceeded(_)) => {
            let backing = SnapshotCacheBacking::Host;
            Ok((
                backend.capture_same_slot_hot_snapshots_batch(handles, backing, 0)?,
                backing,
            ))
        }
        Err(error) => Err(error.into()),
    }
}

fn calibration_transition(
    prior: &Policy,
    current: &Policy,
) -> Result<Option<N2048LivePolicyTransition>> {
    if Arc::ptr_eq(&prior.inputs, &current.inputs) || prior.inputs == current.inputs {
        return Ok(None);
    }
    Ok(Some(
        N2048LivePolicyTransition::calibrate_existing_policy(
            &prior.inputs,
            current
                .inputs
                .live_policy()
                .expect("marked inputs")
                .policy_version,
            current
                .inputs
                .n2048_candidate_asset()
                .expect("N2048 asset")
                .clone(),
        )
        .map_err(Error::request)?,
    ))
}

fn admit_wave(
    backend: &mut GpuClosedLoopBackend,
    wave: &mut [scenario::RoomRun],
    prior: &Policy,
    current: &Policy,
) -> Result<Vec<alife_gpu_backend::GpuBrainHandle>> {
    let transition = calibration_transition(prior, current)?;
    let mut handles = Vec::with_capacity(wave.len());
    let result = (|| {
        for room in wave {
            room.room
                .install_policy(&current.inputs, &current.phenotype)
                .map_err(Error::request)?;
            handles.push(backend.restore_workbench_clone_from_typed_cut(&room.gpu)?);
        }
        if transition.is_some()
            || prior.branches != current.branches
            || prior.vnext_config != current.vnext_config
            || prior.vnext_sparse_edges != current.vnext_sparse_edges
        {
            handles = backend.install_workbench_policy_and_vnext_batch(
                &handles,
                transition.as_ref(),
                Some(&current.branches),
                Some(&current.vnext_config),
                Some(&current.vnext_sparse_edges),
            )?;
        }
        Ok(())
    })();
    match result {
        Ok(()) => Ok(handles),
        Err(error) => {
            finish_wave(backend, &handles, Err(error))?;
            unreachable!("failed wave")
        }
    }
}

fn finish_wave(
    backend: &mut GpuClosedLoopBackend,
    handles: &[alife_gpu_backend::GpuBrainHandle],
    result: Result<()>,
) -> Result<()> {
    match result {
        Ok(()) => Ok(backend.remove_workbench_clones_batch(handles)?),
        Err(error) if error.code == "backend_lost" || handles.is_empty() => Err(error),
        Err(error) => {
            backend.cleanup_failed_workbench_wave(handles)?;
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_wave(
    backend: &mut GpuClosedLoopBackend,
    wave: &mut [scenario::RoomRun],
    handles: &[alife_gpu_backend::GpuBrainHandle],
    revision: u64,
    pressure: WorkbenchPressureControl,
    plasticity: WorkbenchPlasticity,
    emit: bool,
    capture_activations: bool,
) -> Result<bool> {
    let prof = crate::gpu_live_runtime::workbench::workbench_profile_enabled();
    let tb = prof.then(std::time::Instant::now);
    let mut active = Vec::new();
    let mut active_handles = Vec::new();
    for (run, &handle) in wave.iter_mut().zip(handles) {
        if run.room.alive() {
            run.before_tick(emit)?;
            active.push(run);
            active_handles.push(handle);
        }
    }
    if let Some(tb) = tb {
        crate::gpu_live_runtime::workbench::WORKBENCH_PROFILE
            .before_tick_ns
            .fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if active.is_empty() {
        return Ok(false);
    }
    let mut rooms: Vec<_> = active.iter_mut().map(|run| &mut run.room).collect();
    let evidence = tick_rooms(
        backend,
        &mut rooms,
        &active_handles,
        revision,
        pressure,
        plasticity,
        capture_activations,
    )
    .map_err(room_error)?;
    let ta = prof.then(std::time::Instant::now);
    for (run, row) in active.into_iter().zip(evidence) {
        run.after_tick(row)?;
    }
    if let Some(ta) = ta {
        crate::gpu_live_runtime::workbench::WORKBENCH_PROFILE
            .after_tick_ns
            .fetch_add(ta.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    Ok(true)
}

fn same_adapter_digest(backend: &GpuClosedLoopBackend) -> Result<[u64; 4]> {
    alife_runtime::current_backend_provenance(backend, &BrainCapacityClass::n2048())
        .and_then(|provenance| Ok(provenance.same_adapter_digest()?))
        .map_err(|error| Error::new("backend_lost", error))
}

fn check_same_adapter(backend: &GpuClosedLoopBackend, expected: [u64; 4]) -> Result<()> {
    if same_adapter_digest(backend)? != expected {
        return Err(Error::new(
            "backend_lost",
            "adapter identity differs from the admitted checkpoint session",
        ));
    }
    Ok(())
}

fn hex_words(words: [u64; 4]) -> String {
    words.into_iter().map(|w| format!("{w:016x}")).collect()
}

struct TemporaryDirectory {
    path: PathBuf,
}
impl TemporaryDirectory {
    fn new(parent: &Path) -> std::io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = parent.join(format!(
            ".hot-weight-staging-{}-{now}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&path)?;
        }
        #[cfg(not(unix))]
        fs::create_dir(&path)?;
        Ok(Self { path })
    }
}
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = alife_storage::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests;
