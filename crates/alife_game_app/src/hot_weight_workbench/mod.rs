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
    workbench::{tick_rooms_with_replay, validate_workbench_save_envelope, WorkbenchRoom},
    GpuLiveBrainRuntime,
};
use alife_core::{
    validate_n2048_weight_edits, weights_bits_equal, BrainCapacityClass, BrainPhenotype, CandidateActionFamilyDto,
    DecoderHeadDto, DendriticBranchSet, FoundationWeightAsset, LobeKindDto, N2048LivePolicyTransition,
    PhenotypeCompiler, PhenotypeCompilerInputs, ProjectionTypeDto, SignPolicyDto, SynapseAddressInfo, SynapseKindDto,
    SynapseWeightEdit, VNextNeuralConfig, WeightEditGuardrails, WeightEditScope,
};
use alife_gpu_backend::{
    GpuBrainHandle, GpuClosedLoopBackend, GpuHardwareReceipt, GpuRuntimeProfile, GpuSameSlotHotSnapshot,
    GpuTypedCutSnapshot, GpuV11SparseEdge, PreselectedGpuAdapter, SnapshotCacheBacking, WorkbenchAdapterSelector,
    WorkbenchGpuError, WorkbenchPlasticity, WorkbenchPressureControl, WorkbenchSubmissionTelemetry,
};
use alife_runtime::{GpuCheckpointAssetStore, GpuDurableSaveManifest};
use alife_training::CurrentTrainingCheckpointV1;
pub use patch::{
    ExportCheckpointArgs, ExportCheckpointResult, ExportRecipeResult, HotWeightRecipeV1, PatchWeightsArgs,
    PatchWeightsResult,
};
pub use protocol::{run_daemon, run_daemon_with_io};
pub use scenario::{
    MarginMask, MovePropSpec, NavigationTaskSpec, RoomEvaluationOutcome, RoomScenarioSpec, ScenarioAssertion,
    ScenarioSetup, ScenarioSpawnPropSpec, ScheduledUtteranceSpec, TerrainRoomSpec, WorldObjectKindDto,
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
pub use vnext_ppo::{
    PpoCollectArgs, PpoCollectResult, PpoInitArgs, PpoInitResult, PpoRollbackResult, PpoUpdateArgs, PpoUpdateResult,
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
        Self { code, message: error.to_string(), field: None, room_id: None, previous_session_recoverable: false }
    }
    fn request(m: impl std::fmt::Display) -> Self {
        Self::new("invalid_request", m)
    }
    fn source(m: impl std::fmt::Display) -> Self {
        Self::new("invalid_source", m)
    }
    fn room(mut self, id: &str) -> Self {
        self.room_id = Some(id.to_owned());
        self
    }
}

fn req<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(Error::request)
}
fn src<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(Error::source)
}
fn lost<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| Error::new("backend_lost", e))
}
fn ensure(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::request(msg))
    }
}
fn ensure_src(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::source(msg))
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::new("io", e)
    }
}

impl From<WorkbenchGpuError> for Error {
    fn from(e: WorkbenchGpuError) -> Self {
        let code = match e {
            WorkbenchGpuError::CapacityExceeded(_) => "capacity",
            WorkbenchGpuError::Recoverable(_) => "invalid_request",
            WorkbenchGpuError::BackendLost(_) => "backend_lost",
        };
        Self::new(code, e)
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
        if s.is_empty() || s.len() > 20 || (s.len() > 1 && s.starts_with('0')) || !s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err("expected a canonical unsigned decimal string");
        }
        s.parse().map(Self).map_err(|_| "unsigned decimal string overflows u64")
    }
}

impl From<DecimalU64> for String {
    fn from(v: DecimalU64) -> Self {
        v.0.to_string()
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

impl Policy {
    fn vnext_differs(&self, o: &Self) -> bool {
        self.branches != o.branches
            || self.vnext_config != o.vnext_config
            || self.vnext_sparse_edges != o.vnext_sparse_edges
    }

    fn weights_vec(&self) -> Vec<f32> {
        self.phenotype.synapses().iter().map(|s| s.genetic_weight()).collect()
    }

    fn resolve_vnext(
        &self,
        branches: Option<DendriticBranchSet>,
        vnext_config: Option<VNextNeuralConfig>,
        edges: Option<Vec<GpuV11SparseEdge>>,
    ) -> Result<(DendriticBranchSet, VNextNeuralConfig, Vec<GpuV11SparseEdge>)> {
        let n = self.phenotype.neuron_count();
        let cap = usize::from(self.phenotype.cognitive_architecture().dendritic_branch_capacity());
        let branches = branches.unwrap_or_else(|| self.branches.clone());
        req(branches.validate_for_neuron_count(n))?;
        ensure(branches.branches().len() <= cap, "dendritic branches exceed phenotype capacity")?;
        let cfg = vnext_config.unwrap_or(self.vnext_config);
        req(cfg.validate_for_neuron_count(n))?;
        let mut edges = edges.unwrap_or_else(|| self.vnext_sparse_edges.clone());
        let ok = edges.len() <= alife_core::MAX_VNEXT_SPARSE_EDGES
            && edges.iter().all(|e| e.source < n && e.target < n && e.route <= u16::MAX as u32 && e.weight.is_finite());
        ensure(ok, "invalid v11_sparse_edges")?;
        edges.sort_by_key(|e| (e.target, e.source, e.route));
        Ok((branches, cfg, edges))
    }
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

impl PopulationCandidateResult {
    fn from_outcomes(candidate_index: usize, rooms: Vec<scenario::RoomEvaluationOutcome>) -> Self {
        let (passed_count, total_rooms) = (rooms.iter().filter(|r| r.passed).count(), rooms.len());
        Self { candidate_index, all_passed: passed_count == total_rooms, passed_count, total_rooms, rooms }
    }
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
    fn since(a: WorkbenchSubmissionTelemetry, b: WorkbenchSubmissionTelemetry) -> Self {
        let s = |x: u64, y: u64| DecimalU64(x.saturating_sub(y));
        Self {
            inference_queue_submits: s(a.inference_queue_submits, b.inference_queue_submits),
            activation_readback_queue_submits: s(
                a.activation_readback_queue_submits,
                b.activation_readback_queue_submits,
            ),
            eligibility_discard_queue_submits: s(
                a.eligibility_discard_queue_submits,
                b.eligibility_discard_queue_submits,
            ),
            learning_queue_submits: s(a.learning_queue_submits, b.learning_queue_submits),
            rewind_queue_submits: s(a.rewind_queue_submits, b.rewind_queue_submits),
            policy_broadcast_queue_submits: s(a.policy_broadcast_queue_submits, b.policy_broadcast_queue_submits),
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

#[derive(Clone, Copy)]
struct WaveStepCfg {
    revision: u64,
    pressure: WorkbenchPressureControl,
    plasticity: WorkbenchPlasticity,
    emit: bool,
    capture_activations: bool,
    capture_replay: bool,
}

fn validate_eval_limits(max_decisions: usize, max_world_ticks: usize) -> Result<()> {
    ensure(
        (1..=MAX_DECISIONS).contains(&max_decisions) && (1..=8192).contains(&max_world_ticks),
        "decision or world tick limit is out of range",
    )
}

fn collect_outcomes(
    runs: Vec<scenario::RoomRun>,
    include_traces: bool,
    capture_activations: bool,
) -> Result<Vec<scenario::RoomEvaluationOutcome>> {
    runs.into_iter().map(|r| r.outcome(include_traces, capture_activations)).collect()
}

fn install_policy_batch(
    backend: &mut GpuClosedLoopBackend,
    handles: &[GpuBrainHandle],
    tr: Option<&N2048LivePolicyTransition>,
    policy: &Policy,
) -> Result<Vec<GpuBrainHandle>> {
    Ok(backend.install_workbench_policy_and_vnext_batch(
        handles,
        tr,
        Some(&policy.branches),
        Some(&policy.vnext_config),
        Some(&policy.vnext_sparse_edges),
    )?)
}

impl HotWeightWorkbench {
    pub fn new(config: HotWeightWorkbenchConfig) -> Self {
        Self { config, session: None }
    }
    fn session(&self) -> Result<&Session> {
        self.session.as_ref().ok_or_else(|| Error::request("load a checkpoint first"))
    }
    fn session_mut(&mut self) -> Result<&mut Session> {
        self.session.as_mut().ok_or_else(|| Error::request("load a checkpoint first"))
    }

    pub fn load_checkpoint(&mut self, args: LoadCheckpointArgs) -> Result<LoadCheckpointResult> {
        let target = args.max_parallel_slots.unwrap_or(self.config.requested_max_parallel_slots);
        let max_cache = args.max_vram_snapshot_cache_bytes.map_or(self.config.max_vram_snapshot_cache_bytes, |v| v.0);
        ensure(
            (1..=MAX_ROOMS).contains(&target) && max_cache <= MAX_CACHE_BYTES,
            "invalid wave size or VRAM snapshot cache limit",
        )?;
        let source_path = args.checkpoint_path.canonicalize()?;
        let source = src(read_current_training_checkpoint(&source_path))?;
        let source_bytes = fs::read(&source_path)?;
        let source_sha256 = src(source.admitted_source_sha256(&source_bytes))?;
        src(source.require_workbench_calibratable())?;
        let sampling = src(source.saved_training_sampling())?
            .filter(|s| s.counter < u32::MAX)
            .ok_or_else(|| Error::source("saved sampler is missing or exhausted"))?;
        let inputs = source.handoff.compiler_inputs.clone();
        let phenotype = src(PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()))?;
        let weights: Vec<_> = phenotype.synapses().iter().map(|r| r.genetic_weight()).collect();
        ensure_src(
            weights_bits_equal(&weights, &source.handoff.actor.weights),
            "actor genetic bits differ from the saved compiler",
        )?;
        let addresses = src(phenotype.synapse_address_table())?;
        let temp = TemporaryDirectory::new(&std::env::temp_dir())?;
        src(life::materialize(source.life.as_ref().ok_or_else(|| Error::source("private life missing"))?, &temp.path))?;
        let (save_path, assets) = (temp.path.join("world.json"), temp.path.join("world-assets"));
        let (durable, loaded) = src(GpuDurableSaveManifest::open_loaded(&save_path, &assets))?;
        src(validate_workbench_save_envelope(&loaded.save, source.seed))?;
        ensure_src(
            src(durable.load_sleep_transaction_journal(&loaded))?.entries.is_empty(),
            "workbench requires an empty sleep journal",
        )?;
        let organism = loaded.save.creatures[0].organism_id;
        let prod_profile = GpuRuntimeProfile::production_v1();
        let selected = self.preselect(prod_profile)?;
        let store = src(GpuCheckpointAssetStore::new(assets))?;
        let state = loaded.save.creatures[0].gpu_brain.as_ref().ok_or_else(|| Error::source("GPU brain missing"))?;
        src(crate::gpu_live_runtime::workbench::preflight_workbench_restore(
            &store,
            &loaded.save,
            state,
            &selected,
            sampling,
        ))?;
        let selector = selected.selector();
        let mut profile = prod_profile;
        profile.growth_chunk_slots = target.min(32) as u16;
        profile.max_hot_brains = target.max(32) as u32;
        #[cfg(feature = "gpu-tests")]
        if let Some(chunk) = self.config.growth_chunk_slots_override {
            profile.growth_chunk_slots = chunk;
        }
        let next_adapter = src(GpuClosedLoopBackend::preselect_matching_adapter(profile, &selector))?;
        let admitted_slots = GpuClosedLoopBackend::preflight_workbench_wave_slots(&next_adapter, profile, target)?;
        if let Some(prev) = &mut self.session {
            prev.drop_backend();
        }
        let recoverable = self.session.is_some();
        let (session, result) = (|| {
            let import = lost(GpuClosedLoopBackend::new_production_from_preselected_adapter(selected, prod_profile))?;
            let adapter_digest = same_adapter_digest(&import)?;
            let mut runtime =
                lost(GpuLiveBrainRuntime::restore_workbench_audited_continuous_wake(import, &temp.path, sampling))?;
            let (mut base_room, base_cut) = lost(runtime.workbench_import_cut(organism))?;
            let pressure = runtime.workbench_pressure(DEFAULT_GPU_TIME_NS);
            drop(runtime);
            let (inputs, phenotype) = (Arc::new(inputs), Arc::new(phenotype));
            let _ = base_room.install_policy_arc(&inputs, &phenotype);
            let v11 = &base_cut.topology.v11_checkpoint;
            let base = Arc::new(Policy {
                inputs,
                phenotype,
                branches: v11.dendritic_branches.clone(),
                vnext_config: v11.vnext_config,
                vnext_sparse_edges: v11.vnext_sparse_edges.clone(),
                edits: Vec::new(),
                scope: WeightEditScope::RecurrentAndDecoder,
                guardrails: Default::default(),
            });
            let mut backend =
                lost(GpuClosedLoopBackend::new_workbench_from_preselected_adapter(next_adapter, profile))?;
            check_same_adapter(&backend, adapter_digest)?;
            backend.set_workbench_admitted_wave_slots(admitted_slots)?;
            let res = LoadCheckpointResult {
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
                production_logical_heap_capacity_bytes: DecimalU64(pressure.logical_heap_capacity_bytes),
                hardware: backend.hardware_receipt().into(),
            };
            let sess = Session {
                source,
                source_path,
                source_bytes,
                source_sha256,
                base_room,
                base_cut: Arc::new(base_cut),
                base: Arc::clone(&base),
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
                max_cache_bytes: max_cache,
                cuts: BTreeMap::new(),
                ppo: None,
            };
            Ok((sess, res))
        })()
        .map_err(|mut e: Error| {
            e.previous_session_recoverable = recoverable;
            e
        })?;
        self.session = Some(session);
        Ok(result)
    }

    fn preselect(&self, profile: GpuRuntimeProfile) -> Result<PreselectedGpuAdapter> {
        #[cfg(feature = "gpu-tests")]
        if self.config.use_software_vulkan_test_adapter {
            return src(GpuClosedLoopBackend::preselect_software_vulkan_runtime_test_adapter(profile));
        }
        src(GpuClosedLoopBackend::preselect_required_adapter(profile))
    }

    pub fn recover_backend(&mut self) -> Result<RecoverBackendResult> {
        let s = self.session_mut()?;
        s.reopen_backend()?;
        Ok(RecoverBackendResult {
            revision: DecimalU64(s.revision),
            admitted_wave_slots: s.admitted_slots,
            cut_count: s.cuts.len(),
            hardware: s.backend.as_ref().expect("reopened").hardware_receipt().into(),
        })
    }

    pub fn clear_cuts(&mut self) -> Result<serde_json::Value> {
        let s = self.session_mut()?;
        s.unpin()?;
        let cleared = s.cuts.len();
        s.cuts.clear();
        Ok(serde_json::json!({ "cleared_cuts": cleared, "cut_count": 0 }))
    }

    pub fn list_synapses(&self, args: ListSynapsesArgs) -> Result<ListSynapsesResult> {
        let s = self.session()?;
        let (limit, offset) = (args.limit.unwrap_or(256), args.offset.unwrap_or(0));
        ensure((1..=2048).contains(&limit), "limit must be between 1 and 2048")?;
        let (mut rows, mut total_matching) = (Vec::new(), 0);
        for (row, cur) in s.addresses.iter().zip(s.current.phenotype.synapses()) {
            let bits = cur.genetic_weight().to_bits();
            if args.kind.is_some_and(|v| v != row.kind)
                || args.decoder_head.is_some_and(|v| Some(v) != row.decoder_head)
                || args.decoder_family.is_some_and(|v| Some(v) != row.decoder_family)
                || args.source_lobe.is_some_and(|v| v != row.source_lobe)
                || args.target_lobe.is_some_and(|v| v != row.target_lobe)
                || args.projection_type.is_some_and(|v| v != row.projection_type)
                || args.sign_policy.is_some_and(|v| v != row.sign_policy)
                || (args.modified_only && row.genetic_weight_bits == bits)
            {
                continue;
            }
            if total_matching >= offset && rows.len() < limit {
                rows.push(SynapseAddressInfo { genetic_weight_bits: bits, ..row.clone() });
            }
            total_matching += 1;
        }
        Ok(ListSynapsesResult { offset, limit, total_matching, rows })
    }

    pub fn capture_cut(&mut self, args: CaptureCutArgs) -> Result<CaptureCutResult> {
        let s = self.session_mut()?;
        let ticks = args.pre_step_ticks.unwrap_or(0);
        let ok = (1..=128).contains(&args.cut_id.len())
            && !s.cuts.contains_key(&args.cut_id)
            && s.cuts.len() < MAX_CUTS
            && (1..=MAX_ROOMS).contains(&args.suite.len())
            && ticks <= 256;
        ensure(ok, "invalid cut ID, room count, or pre-step count")?;
        let (mut seen, mut rooms) = (BTreeSet::new(), Vec::new());
        for spec in args.suite {
            if !(1..=128).contains(&spec.room_id.len()) || !seen.insert(spec.room_id.clone()) {
                return Err(Error::request("room IDs must be unique and 1 to 128 bytes").room(&spec.room_id));
            }
            let mut room = s.base_room.clone();
            room.biochemical_atp = args.biochemical_atp;
            rooms.push(scenario::RoomCut::new(spec, room, Arc::clone(&s.base_cut), &s.current.phenotype, ticks)?);
        }
        let mut cut = Cut { revision: s.revision, policy: Arc::clone(&s.current), rooms };
        if ticks > 0 || s.revision != 0 {
            let (base, current) = (Arc::clone(&s.base), Arc::clone(&s.current));
            let (slots, rev) = (s.admitted_slots, s.revision);
            let scratch = if ticks == 0 { 1 } else { cut.rooms.len().min(slots) };
            let can = s.backend_mut()?.can_admit_workbench_scratch(scratch).map_err(Error::from);
            if !s.track_backend_failure(can)? {
                s.unpin()?;
            }
            let cfg = WaveStepCfg {
                revision: rev,
                pressure: s.pressure(args.controlled_gpu_time_ns),
                plasticity: args.pre_step_plasticity.unwrap_or(WorkbenchPlasticity::Active),
                emit: false,
                capture_activations: false,
                capture_replay: false,
            };
            let res = capture_cut_gpu(s.backend_mut()?, &mut cut, &base, &current, slots, ticks, cfg);
            s.track_backend_failure(res)?;
        }
        let res = CaptureCutResult {
            cut_id: args.cut_id.clone(),
            biochemical_atp: args.biochemical_atp,
            captured_at_revision: DecimalU64(cut.revision),
            room_count: cut.rooms.len(),
            room_ticks: cut
                .rooms
                .iter()
                .map(|r| (r.spec.room_id.clone(), DecimalU64(r.room.world.tick().raw())))
                .collect(),
            pin_eligible: cut.rooms.len() <= s.admitted_slots,
            published_openings: cut
                .rooms
                .iter()
                .filter_map(|r| r.opening.clone().map(|o| (r.spec.room_id.clone(), o)))
                .collect(),
        };
        s.cuts.insert(args.cut_id, cut);
        Ok(res)
    }

    pub fn evaluate(&mut self, args: EvaluateArgs) -> Result<EvaluateResult> {
        validate_eval_limits(args.max_decisions, args.max_world_ticks)?;
        let s = self.session_mut()?;
        let (cut, selected) = s.select_cut_rooms(&args.cut_id, &args.room_ids)?;
        let (prior, slots) = (Arc::clone(&cut.policy), s.admitted_slots);
        let pin_eligible = cut.rooms.len() <= slots;
        let mut runs = collect_runs(cut, &selected, pin_eligible);
        // Zero-step cuts share pre-decision GPU state; only host world differs. Lived cuts own distinct snapshots.
        let exact_src = cut.revision == 0 && runs.iter().all(|r| Arc::ptr_eq(&r.gpu, &s.base_cut));
        let reused_src = pin_eligible
            && exact_src
            && s.pinned
                .as_ref()
                .is_some_and(|p| p.id != args.cut_id && p.exact_source_slots && p.handles.len() >= runs.len());
        let (current, rev) = (Arc::clone(&s.current), s.revision);
        let steps = args.max_decisions.min(args.max_world_ticks);
        let cfg = WaveStepCfg {
            revision: rev,
            pressure: s.pressure(args.controlled_gpu_time_ns),
            plasticity: args.plasticity_mode,
            emit: true,
            capture_activations: args.capture_activations,
            capture_replay: false,
        };
        let before = s.backend_mut()?.workbench_submission_telemetry();
        if pin_eligible {
            let cap = s.max_cache_bytes;
            if reused_src {
                s.pinned.as_mut().expect("checked source slots").id = args.cut_id.clone();
            }
            if s.pinned.as_ref().is_none_or(|p| p.id != args.cut_id) {
                s.unpin()?;
                let res = (|| {
                    let b = s.backend_mut()?;
                    let h = admit_wave(b, &mut runs, &prior, &current)?;
                    pin_admitted(b, args.cut_id.clone(), exact_src, &current, h, cap)
                })();
                s.pinned = Some(s.track_backend_failure(res)?);
            }
            let mut pin = s.pinned.take().expect("cut pinned");
            let pos: Vec<_> = runs
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (selected.is_empty() || selected.contains(&r.id)).then_some(i))
                .collect();
            let prep = (|| {
                let b = s.backend_mut()?;
                sync_pin_policy(b, &mut pin, &current, cap, true)?;
                let h: Vec<_> = pos.iter().map(|&i| pin.handles[i]).collect();
                let sn: Vec<_> = pos.iter().map(|&i| &pin.snapshots[i]).collect();
                b.restore_same_slot_hot_snapshots_batch(&h, &sn)?;
                Ok(h)
            })();
            let (pin, handles) = s.finish_pinned_prep(pin, prep)?;
            runs.retain(|r| selected.is_empty() || selected.contains(&r.id));
            let res = (|| {
                for r in &mut runs {
                    req(r.room.install_policy_arc(&current.inputs, &current.phenotype))?;
                }
                run_wave_steps(s.backend_mut()?, &mut runs, &handles, steps, cfg)
            })();
            s.finish_pinned_run(pin, res)?;
        } else {
            s.unpin()?;
            s.run_unpinned_waves(&mut runs, &prior, &current, steps, cfg)?;
        }
        let outcomes = collect_outcomes(runs, args.include_decision_traces, args.capture_activations)?;
        let after = s.backend_mut()?.workbench_submission_telemetry();
        Ok(s.build_evaluate_result(
            args.cut_id,
            args.plasticity_mode,
            (pin_eligible, reused_src),
            outcomes,
            (before, after),
        ))
    }

    /// Evaluates a population of distinct dendritic/vNext policy candidates
    /// against the same cut in mega-batched GPU waves (`K * R <= admitted_slots`),
    /// producing bit-exact outcomes identical to sequential `patch_weights` + `evaluate`.
    pub fn evaluate_population(&mut self, args: EvaluatePopulationArgs) -> Result<EvaluatePopulationResult> {
        validate_eval_limits(args.max_decisions, args.max_world_ticks)?;
        ensure((1..=256).contains(&args.candidates.len()), "population must contain 1..=256 candidates")?;
        let s = self.session_mut()?;
        let (cut, selected) = s.select_cut_rooms(&args.cut_id, &args.room_ids)?;
        let current = Arc::clone(&s.current);
        let validated: Vec<_> = args
            .candidates
            .into_iter()
            .map(|c| {
                let v = current.resolve_vnext(c.v11_dendritic_branches, c.vnext_config, c.v11_sparse_edges)?;
                ensure(
                    v.1.kv_scratchpad_enabled == current.vnext_config.kv_scratchpad_enabled,
                    "evaluate_population requires uniform kv_scratchpad_enabled",
                )?;
                Ok(v)
            })
            .collect::<Result<_>>()?;
        let tmpl: Vec<_> =
            cut.rooms.iter().filter(|r| selected.is_empty() || selected.contains(&r.spec.room_id)).collect();
        let r_count = tmpl.len();
        ensure(r_count > 0, "no rooms selected")?;
        let (slots, prior) = (s.admitted_slots, Arc::clone(&cut.policy));
        let exact_src = cut.revision == 0 && tmpl.iter().all(|r| Arc::ptr_eq(&r.gpu, &s.base_cut));
        let (rev, cap) = (s.revision, s.max_cache_bytes);
        let steps = args.max_decisions.min(args.max_world_ticks);
        let cfg = WaveStepCfg {
            revision: rev,
            pressure: s.pressure(args.controlled_gpu_time_ns),
            plasticity: args.plasticity_mode,
            emit: true,
            capture_activations: args.capture_activations,
            capture_replay: false,
        };
        let (base_cut, base_policy) = (Arc::clone(&s.base_cut), Arc::clone(&s.base));
        let before = s.backend_mut()?.workbench_submission_telemetry();
        let (mut results, mut wave_count) = (Vec::with_capacity(validated.len()), 0usize);

        if exact_src && r_count <= slots {
            let per_wave = (slots / r_count).max(1);
            let needed = validated.len().min(per_wave) * r_count;
            if s.pinned.as_ref().is_none_or(|p| !p.exact_source_slots || p.handles.len() < needed) {
                s.unpin()?;
                let pool = slots.max(needed);
                let res = (|| {
                    let b = s.backend_mut()?;
                    let h = admit_source_pool(b, &base_cut, &base_policy, &current, pool)?;
                    pin_admitted(b, args.cut_id.clone(), true, &current, h, cap)
                })();
                s.pinned = Some(s.track_backend_failure(res)?);
            }
            let mut pin = s.pinned.take().expect("population pool pinned");
            let sync = (|| sync_pin_policy(s.backend_mut()?, &mut pin, &current, cap, false))();
            let (mut pin, ()) = s.finish_pinned_prep(pin, sync)?;
            let wave_res = (|| {
                for (wi, chunk) in validated.chunks(per_wave).enumerate() {
                    wave_count += 1;
                    let (k, n_act) = (chunk.len(), chunk.len() * r_count);
                    let act_h = &pin.handles[..n_act];
                    let act_sn: Vec<_> = pin.snapshots[..n_act].iter().collect();
                    let b = s.backend_mut()?;
                    b.restore_same_slot_hot_snapshots_batch(act_h, &act_sn)?;
                    let groups: Vec<_> = chunk
                        .iter()
                        .enumerate()
                        .map(|(ci, (br, vc, ed))| (&act_h[ci * r_count..(ci + 1) * r_count], br, vc, ed.as_slice()))
                        .collect();
                    b.install_workbench_per_group_vnext_policies(&groups)?;
                    pin.policy_uniform = false;
                    let cut_rooms = &s.cuts.get(&args.cut_id).expect("cut validated").rooms;
                    let mut wave_runs = Vec::with_capacity(n_act);
                    for _ in 0..k {
                        for room in
                            cut_rooms.iter().filter(|r| selected.is_empty() || selected.contains(&r.spec.room_id))
                        {
                            let mut run = room.run();
                            req(run.room.install_policy_arc(&current.inputs, &current.phenotype))?;
                            wave_runs.push(run);
                        }
                    }
                    run_wave_steps(s.backend_mut()?, &mut wave_runs, act_h, steps, cfg)?;
                    let mut all = collect_outcomes(wave_runs, args.include_decision_traces, args.capture_activations)?
                        .into_iter();
                    for ci in 0..k {
                        results.push(PopulationCandidateResult::from_outcomes(
                            wi * per_wave + ci,
                            all.by_ref().take(r_count).collect(),
                        ));
                    }
                }
                Ok(())
            })();
            s.finish_pinned_run(pin, wave_res)?;
        } else {
            s.unpin()?;
            for (ci, (branches, vnext_config, vnext_sparse_edges)) in validated.into_iter().enumerate() {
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
                let mut runs = collect_runs(s.cuts.get(&args.cut_id).expect("cut validated"), &selected, false);
                wave_count += s.run_unpinned_waves(&mut runs, &prior, &cand_policy, steps, cfg)?;
                let outcomes = collect_outcomes(runs, args.include_decision_traces, args.capture_activations)?;
                results.push(PopulationCandidateResult::from_outcomes(ci, outcomes));
            }
        }
        let after = s.backend_mut()?.workbench_submission_telemetry();
        Ok(EvaluatePopulationResult {
            cut_id: args.cut_id,
            revision: DecimalU64(rev),
            plasticity_mode: args.plasticity_mode,
            admitted_wave_slots: slots,
            wave_count,
            candidate_count: results.len(),
            results,
            measured_gpu_wall_ns: DecimalU64(after.gpu_wall_ns.saturating_sub(before.gpu_wall_ns)),
            submission_telemetry: SubmissionTelemetry::since(after, before),
            memory_accounting: s.memory_accounting(),
        })
    }
}

fn collect_runs(cut: &Cut, selected: &BTreeSet<String>, include_all: bool) -> Vec<scenario::RoomRun> {
    cut.rooms
        .iter()
        .filter(|r| include_all || selected.is_empty() || selected.contains(&r.spec.room_id))
        .map(scenario::RoomCut::run)
        .collect()
}

impl Session {
    fn build_evaluate_result(
        &self,
        cut_id: String,
        plasticity_mode: WorkbenchPlasticity,
        (pinned_same_slot, reused_source_slots_across_cuts): (bool, bool),
        rooms: Vec<scenario::RoomEvaluationOutcome>,
        (before, after): (WorkbenchSubmissionTelemetry, WorkbenchSubmissionTelemetry),
    ) -> EvaluateResult {
        let (passed_count, total_rooms) = (rooms.iter().filter(|r| r.passed).count(), rooms.len());
        EvaluateResult {
            cut_id,
            revision: DecimalU64(self.revision),
            plasticity_mode,
            admitted_wave_slots: self.admitted_slots,
            wave_count: total_rooms.div_ceil(self.admitted_slots),
            pinned_same_slot,
            reused_source_slots_across_cuts,
            all_passed: passed_count == total_rooms,
            passed_count,
            total_rooms,
            rooms,
            measured_gpu_wall_ns: DecimalU64(after.gpu_wall_ns.saturating_sub(before.gpu_wall_ns)),
            submission_telemetry: SubmissionTelemetry::since(after, before),
            memory_accounting: self.memory_accounting(),
        }
    }

    fn select_cut_rooms(&self, cut_id: &str, room_ids: &Option<Vec<String>>) -> Result<(&Cut, BTreeSet<String>)> {
        let cut = self.cuts.get(cut_id).ok_or_else(|| Error::request("unknown cut ID"))?;
        let sel: BTreeSet<_> = room_ids.iter().flatten().cloned().collect();
        let ok = !room_ids.as_ref().is_some_and(|ids| ids.is_empty() || ids.len() != sel.len())
            && sel.iter().all(|id| cut.rooms.iter().any(|r| r.spec.room_id == *id));
        ensure(ok, "room IDs must identify a unique nonempty subset")?;
        Ok((cut, sel))
    }

    fn compile_calibrated_policy(
        &self,
        weights: Vec<f32>,
        verify_bits: bool,
    ) -> Result<(Arc<PhenotypeCompilerInputs>, Arc<BrainPhenotype>)> {
        let stage = self.base.inputs.n2048_candidate_asset().expect("marked asset").manifest().training_stage();
        let expected = verify_bits.then(|| weights.clone());
        let asset = req(FoundationWeightAsset::from_trained_weights(&self.base.phenotype, weights, stage))?;
        let tr = req(N2048LivePolicyTransition::calibrate_existing_policy(
            &self.base.inputs,
            self.source.handoff.policy_version,
            asset,
        ))?;
        if let Some(exp) = expected {
            let syns = tr.next_phenotype().synapses();
            ensure(
                syns.len() == exp.len()
                    && syns.iter().zip(&exp).all(|(s, w)| s.genetic_weight().to_bits() == w.to_bits()),
                "calibration compiler changed requested weight bits",
            )?;
        }
        Ok((Arc::new(tr.next_inputs().clone()), Arc::new(tr.next_phenotype().clone())))
    }

    fn open_production_backend(
        &self,
        profile: GpuRuntimeProfile,
        preselect_code: &'static str,
    ) -> Result<GpuClosedLoopBackend> {
        let sel = GpuClosedLoopBackend::preselect_matching_adapter(profile, &self.selector)
            .map_err(|e| Error::new(preselect_code, e))?;
        lost(GpuClosedLoopBackend::new_production_from_preselected_adapter(sel, profile))
    }

    fn finish_pinned_prep<T>(&mut self, pin: PinnedCut, res: Result<T>) -> Result<(PinnedCut, T)> {
        match res {
            Ok(val) => Ok((pin, val)),
            Err(err) => {
                self.pinned = Some(pin);
                let err = self.track_backend_failure::<()>(Err(err)).unwrap_err();
                if self.pinned.as_ref().is_some_and(|p| p.snapshots.is_empty()) {
                    self.unpin()?;
                }
                Err(err)
            }
        }
    }

    fn finish_pinned_run(&mut self, pin: PinnedCut, res: Result<()>) -> Result<()> {
        match res {
            Ok(()) => {
                self.pinned = Some(pin);
                Ok(())
            }
            Err(err) if err.code == "backend_lost" => {
                drop(pin);
                self.track_backend_failure(Err(err))
            }
            Err(err) => {
                let PinnedCut { handles, snapshots, .. } = pin;
                drop(snapshots);
                let clean = self.backend_mut()?.cleanup_failed_workbench_wave(&handles).map_err(Error::from);
                self.track_backend_failure(clean)?;
                Err(err)
            }
        }
    }

    fn run_unpinned_waves(
        &mut self,
        runs: &mut [scenario::RoomRun],
        prior: &Policy,
        policy: &Policy,
        steps: usize,
        cfg: WaveStepCfg,
    ) -> Result<usize> {
        let (slots, mut waves) = (self.admitted_slots, 0);
        let res = (|| {
            let b = self.backend_mut()?;
            for wave in runs.chunks_mut(slots) {
                waves += 1;
                let h = admit_wave(b, wave, prior, policy)?;
                let r = run_wave_steps(b, wave, &h, steps, cfg);
                finish_wave(b, &h, r)?;
            }
            Ok(())
        })();
        self.track_backend_failure(res)?;
        Ok(waves)
    }

    fn memory_accounting(&self) -> MemoryAccounting {
        MemoryAccounting {
            single_resident_logical_heap_bytes: DecimalU64(self.pressure.logical_heap_used_bytes),
            production_logical_heap_capacity_bytes: DecimalU64(self.pressure.logical_heap_capacity_bytes),
            admitted_wave_slots: self.admitted_slots,
            active_clone_slots: self.pinned.as_ref().map_or(0, |p| p.handles.len()),
            pinned_cut_id: self.pinned.as_ref().map(|p| p.id.clone()),
            cache_backing: self.pinned.as_ref().map(|p| p.backing),
            vram_snapshot_cache_bytes: DecimalU64(
                self.backend.as_ref().map_or(0, GpuClosedLoopBackend::workbench_vram_cache_bytes),
            ),
            max_vram_snapshot_cache_bytes: DecimalU64(self.max_cache_bytes),
            cut_count: self.cuts.len(),
        }
    }

    fn unpin(&mut self) -> Result<()> {
        if let Some(PinnedCut { snapshots, handles, .. }) = self.pinned.take() {
            drop(snapshots);
            let res = self.backend_mut()?.remove_workbench_clones_batch(&handles).map_err(Error::from);
            self.track_backend_failure(res)?;
        }
        Ok(())
    }

    fn drop_backend(&mut self) {
        self.pinned.take();
        self.backend.take();
    }

    fn pressure(&self, time: Option<DecimalU64>) -> WorkbenchPressureControl {
        WorkbenchPressureControl { completed_gpu_time_ns: time.map_or(DEFAULT_GPU_TIME_NS, |v| v.0), ..self.pressure }
    }

    fn backend_mut(&mut self) -> Result<&mut GpuClosedLoopBackend> {
        self.backend.as_mut().ok_or_else(|| {
            let mut e = Error::new("backend_lost", "recover the GPU backend before running a room");
            e.previous_session_recoverable = true;
            e
        })
    }

    fn track_backend_failure<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|mut e| {
            if e.code == "backend_lost" {
                self.drop_backend();
                e.previous_session_recoverable = true;
            }
            e
        })
    }

    fn reopen_backend(&mut self) -> Result<()> {
        self.drop_backend();
        let res = (|| {
            let sel = lost(GpuClosedLoopBackend::preselect_matching_adapter(self.profile, &self.selector))?;
            let mut b = lost(GpuClosedLoopBackend::new_workbench_from_preselected_adapter(sel, self.profile))?;
            check_same_adapter(&b, self.adapter_digest)?;
            b.set_workbench_admitted_wave_slots(self.admitted_slots)?;
            Ok(b)
        })();
        self.backend = Some(self.track_backend_failure(res)?);
        Ok(())
    }
}

fn capture_cut_gpu(
    b: &mut GpuClosedLoopBackend,
    cut: &mut Cut,
    base: &Policy,
    cur: &Policy,
    slots: usize,
    ticks: usize,
    cfg: WaveStepCfg,
) -> Result<()> {
    if ticks == 0 {
        let mut run = cut.rooms[0].run();
        let h = admit_wave(b, std::slice::from_mut(&mut run), base, cur)?;
        return match b.capture_workbench_typed_cut(h[0], run.room.world.tick()) {
            Ok(snap) => {
                finish_wave(b, &h, Ok(()))?;
                let snap = Arc::new(snap);
                for room in &mut cut.rooms {
                    room.install_cut_policy(cur, Arc::clone(&snap))?;
                }
                Ok(())
            }
            Err(e) => finish_wave(b, &h, Err(e.into())),
        };
    }
    for wave in cut.rooms.chunks_mut(slots) {
        let mut runs: Vec<_> = wave.iter().map(scenario::RoomCut::run).collect();
        let h = admit_wave(b, &mut runs, base, cur)?;
        let res = (|| {
            for _ in 0..ticks {
                advance_wave(b, &mut runs, &h, cfg)?;
                if let Some(dead) = runs.iter().find(|r| !r.room.alive()) {
                    return Err(Error::request("actor died before the cut").room(&dead.id));
                }
            }
            for ((room, run), &handle) in wave.iter_mut().zip(runs).zip(&h) {
                run.validate_teaching(true)?;
                let snap = b.capture_workbench_typed_cut(handle, run.room.world.tick())?;
                room.commit_cut(run, Arc::new(snap));
            }
            Ok(())
        })();
        finish_wave(b, &h, res)?;
    }
    Ok(())
}

fn pin_admitted(
    b: &mut GpuClosedLoopBackend,
    id: String,
    exact: bool,
    policy: &Arc<Policy>,
    handles: Vec<GpuBrainHandle>,
    cap: u64,
) -> Result<PinnedCut> {
    match capture_hot_cache(b, &handles, cap) {
        Ok((snapshots, backing)) => Ok(PinnedCut {
            id,
            exact_source_slots: exact,
            policy_uniform: true,
            policy: Arc::clone(policy),
            handles,
            snapshots,
            backing,
        }),
        Err(e) => {
            finish_wave(b, &handles, Err(e))?;
            unreachable!("failed pin")
        }
    }
}

fn admit_source_pool(
    b: &mut GpuClosedLoopBackend,
    base_cut: &GpuTypedCutSnapshot,
    base: &Policy,
    cur: &Policy,
    pool: usize,
) -> Result<Vec<GpuBrainHandle>> {
    let tr = calibration_transition(base, cur)?;
    let mut handles = Vec::with_capacity(pool);
    let res = (|| {
        for _ in 0..pool {
            handles.push(b.restore_workbench_clone_from_typed_cut(base_cut)?);
        }
        if tr.is_some() || base.vnext_differs(cur) {
            handles = install_policy_batch(b, &handles, tr.as_ref(), cur)?;
        }
        Ok(())
    })();
    match res {
        Ok(()) => Ok(handles),
        Err(e) => {
            finish_wave(b, &handles, Err(e))?;
            unreachable!("failed pool admit")
        }
    }
}

fn sync_pin_policy(
    b: &mut GpuClosedLoopBackend,
    pin: &mut PinnedCut,
    cur: &Arc<Policy>,
    cap: u64,
    sync_vnext: bool,
) -> Result<()> {
    if sync_vnext && pin.policy_uniform && Arc::ptr_eq(&pin.policy, cur) {
        return Ok(());
    }
    let tr = calibration_transition(&pin.policy, cur)?;
    let vnext_changed = !pin.policy_uniform || pin.policy.vnext_differs(cur);
    let kv_toggled = pin.policy.vnext_config.kv_scratchpad_enabled != cur.vnext_config.kv_scratchpad_enabled;
    if tr.is_none() && !kv_toggled {
        if sync_vnext && vnext_changed {
            if !pin.policy_uniform {
                b.install_workbench_per_group_vnext_policies(&[(
                    &pin.handles,
                    &cur.branches,
                    &cur.vnext_config,
                    &cur.vnext_sparse_edges,
                )])?;
            } else {
                pin.handles = install_policy_batch(b, &pin.handles, None, cur)?;
            }
            for sn in &mut pin.snapshots {
                sn.update_v11_policy_in_place(
                    Some(&cur.branches),
                    Some(&cur.vnext_config),
                    Some(&cur.vnext_sparse_edges),
                )?;
            }
        }
        if sync_vnext {
            (pin.policy, pin.policy_uniform) = (Arc::clone(cur), true);
        }
    } else {
        let snaps: Vec<_> = pin.snapshots.iter().collect();
        b.restore_same_slot_hot_snapshots_batch(&pin.handles, &snaps)?;
        if !sync_vnext || tr.is_some() || vnext_changed {
            pin.handles = install_policy_batch(b, &pin.handles, tr.as_ref(), cur)?;
            pin.snapshots.clear();
            (pin.snapshots, pin.backing) = capture_hot_cache(b, &pin.handles, cap)?;
        }
        (pin.policy, pin.policy_uniform) = (Arc::clone(cur), true);
    }
    Ok(())
}

fn capture_hot_cache(
    b: &mut GpuClosedLoopBackend,
    handles: &[GpuBrainHandle],
    cap: u64,
) -> Result<(Vec<GpuSameSlotHotSnapshot>, SnapshotCacheBacking)> {
    let pref = SnapshotCacheBacking::Vram;
    match b.capture_same_slot_hot_snapshots_batch(handles, pref, cap) {
        Ok(snaps) => Ok((snaps, pref)),
        Err(WorkbenchGpuError::CapacityExceeded(_)) => {
            let host = SnapshotCacheBacking::Host;
            Ok((b.capture_same_slot_hot_snapshots_batch(handles, host, 0)?, host))
        }
        Err(e) => Err(e.into()),
    }
}

fn calibration_transition(prior: &Policy, cur: &Policy) -> Result<Option<N2048LivePolicyTransition>> {
    if Arc::ptr_eq(&prior.inputs, &cur.inputs) || prior.inputs == cur.inputs {
        return Ok(None);
    }
    let ver = cur.inputs.live_policy().expect("marked inputs").policy_version;
    let asset = cur.inputs.n2048_candidate_asset().expect("N2048 asset").clone();
    Ok(Some(req(N2048LivePolicyTransition::calibrate_existing_policy(&prior.inputs, ver, asset))?))
}

fn admit_wave(
    b: &mut GpuClosedLoopBackend,
    wave: &mut [scenario::RoomRun],
    prior: &Policy,
    cur: &Policy,
) -> Result<Vec<GpuBrainHandle>> {
    let tr = calibration_transition(prior, cur)?;
    let mut handles = Vec::with_capacity(wave.len());
    let res = (|| {
        for r in wave {
            req(r.room.install_policy(&cur.inputs, &cur.phenotype))?;
            handles.push(b.restore_workbench_clone_from_typed_cut(&r.gpu)?);
        }
        if tr.is_some() || prior.vnext_differs(cur) {
            handles = install_policy_batch(b, &handles, tr.as_ref(), cur)?;
        }
        Ok(())
    })();
    match res {
        Ok(()) => Ok(handles),
        Err(e) => {
            finish_wave(b, &handles, Err(e))?;
            unreachable!("failed wave")
        }
    }
}

fn finish_wave(b: &mut GpuClosedLoopBackend, handles: &[GpuBrainHandle], res: Result<()>) -> Result<()> {
    match res {
        Ok(()) => Ok(b.remove_workbench_clones_batch(handles)?),
        Err(e) if e.code == "backend_lost" || handles.is_empty() => Err(e),
        Err(e) => {
            b.cleanup_failed_workbench_wave(handles)?;
            Err(e)
        }
    }
}

fn run_wave_steps(
    b: &mut GpuClosedLoopBackend,
    wave: &mut [scenario::RoomRun],
    handles: &[GpuBrainHandle],
    steps: usize,
    cfg: WaveStepCfg,
) -> Result<()> {
    for _ in 0..steps {
        if !advance_wave(b, wave, handles, cfg)? {
            break;
        }
    }
    Ok(())
}

fn advance_wave(
    b: &mut GpuClosedLoopBackend,
    wave: &mut [scenario::RoomRun],
    handles: &[GpuBrainHandle],
    cfg: WaveStepCfg,
) -> Result<bool> {
    let prof = crate::gpu_live_runtime::workbench::workbench_profile_enabled();
    let tb = prof.then(std::time::Instant::now);
    let (mut active, mut active_h) = (Vec::new(), Vec::new());
    for (run, &h) in wave.iter_mut().zip(handles) {
        if run.room.alive() {
            run.before_tick(cfg.emit)?;
            active.push(run);
            active_h.push(h);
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
    let mut rooms: Vec<_> = active.iter_mut().map(|r| &mut r.room).collect();
    let ev = tick_rooms_with_replay(
        b,
        &mut rooms,
        &active_h,
        cfg.revision,
        cfg.pressure,
        cfg.plasticity,
        cfg.capture_activations,
        cfg.capture_replay,
    )
    .map_err(room_error)?;
    let ta = prof.then(std::time::Instant::now);
    for (run, row) in active.into_iter().zip(ev) {
        run.after_tick(row)?;
    }
    if let Some(ta) = ta {
        crate::gpu_live_runtime::workbench::WORKBENCH_PROFILE
            .after_tick_ns
            .fetch_add(ta.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    Ok(true)
}

fn same_adapter_digest(b: &GpuClosedLoopBackend) -> Result<[u64; 4]> {
    lost(
        alife_runtime::current_backend_provenance(b, &BrainCapacityClass::n2048())
            .and_then(|p| Ok(p.same_adapter_digest()?)),
    )
}

fn check_same_adapter(b: &GpuClosedLoopBackend, expected: [u64; 4]) -> Result<()> {
    if same_adapter_digest(b)? != expected {
        return Err(Error::new("backend_lost", "adapter identity differs from the admitted checkpoint session"));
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
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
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
