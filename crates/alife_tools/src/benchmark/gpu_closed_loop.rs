//! Validation and orchestration for measured GPU benchmarks.

use std::{collections::BTreeSet, fs, path::Path};

use alife_core::{
    BrainActivityPolicyV1, BrainCapacityClass, BrainClassId, CanonicalDigestBuilder, PhenotypeEvidenceManifest,
    PhenotypeHash, SchemaKind, SchemaVersions, SensorProfile,
};
pub use alife_core::{
    GpuClosedLoopBenchmarkProtocolV1, GPU_CLOSED_LOOP_BENCHMARK_BASE_SEED, GPU_CLOSED_LOOP_BENCHMARK_MEASURED_TICKS,
    GPU_CLOSED_LOOP_BENCHMARK_PROTOCOL_VERSION, GPU_CLOSED_LOOP_BENCHMARK_SCHEMA,
    GPU_CLOSED_LOOP_BENCHMARK_TIMESTAMP_SCOPE_SPLIT, GPU_CLOSED_LOOP_BENCHMARK_WARMUP_TICKS,
};
use alife_game_app::{
    compile_gpu_closed_loop_benchmark_phenotype, run_gpu_closed_loop_benchmark_trial, GpuClosedLoopBenchmarkTrialError,
    GpuClosedLoopBenchmarkTrialOptions,
};
use alife_gpu_backend::GpuAdmissionReceipt;
use alife_world::GpuBackendProvenanceSave;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub const GPU_CLOSED_LOOP_BENCHMARK_P95_INDEX: usize = 972;
pub const GPU_BENCHMARK_UNAVAILABLE_NO_ADAPTER: u16 = 1;
pub const GPU_BENCHMARK_UNAVAILABLE_REQUIRED_CAPABILITY: u16 = 2;
pub const GPU_BENCHMARK_UNAVAILABLE_ADMISSION: u16 = 3;

const ENVIRONMENT_DOMAIN: &[u8] = b"alife.gpu.closed-loop-benchmark.environment.v1";
const ADAPTER_IDENTITY_DOMAIN: &[u8] = b"alife.gpu.closed-loop-benchmark.adapter.v1";
const ROW_DOMAIN: &[u8] = b"alife.gpu.closed-loop-benchmark.row.v1";
const MANIFEST_DOMAIN: &[u8] = b"alife.gpu.closed-loop-benchmark.manifest.v1";
const TARGETS_DOMAIN: &[u8] = b"alife.gpu.closed-loop-benchmark.targets.v1";

#[derive(Debug, Error)]
pub enum GpuBenchmarkError {
    #[error("Invalid GPU benchmark: {0}")]
    Contract(&'static str),
    #[error("Invalid GPU benchmark: {0}")]
    ContractDetail(String),
    #[error(transparent)]
    Core(#[from] alife_core::ScaffoldContractError),
    #[error(transparent)]
    Persistence(#[from] alife_world::PersistenceError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBenchmarkStatus {
    Completed,
    Missed,
    Unavailable { reason_code: u16 },
}

fn adapter_identity_or_zero(adapter: Option<&GpuBackendProvenanceSave>) -> Result<[u64; 4], GpuBenchmarkError> {
    Ok(adapter.map(adapter_identity_digest).transpose()?.unwrap_or([0; 4]))
}

fn convert_raw_tick_ns(inference: &[u64], plasticity: &[u64], period_q24: u64) -> Result<Vec<u64>, GpuBenchmarkError> {
    let mut out = Vec::with_capacity(inference.len());
    for (&inf, &pla) in inference.iter().zip(plasticity) {
        out.push(
            timestamp_ticks_to_ns(inf, period_q24)?
                .checked_add(timestamp_ticks_to_ns(pla, period_q24)?)
                .ok_or(GpuBenchmarkError::Contract("timing sum overflow"))?,
        );
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBenchmarkEnvironmentReceipt {
    pub schema_version: u16,
    pub availability_reason_code: u16,
    pub adapter: Option<GpuBackendProvenanceSave>,
    pub adapter_identity_digest_or_zero: [u64; 4],
    pub environment_digest: [u64; 4],
}

impl GpuBenchmarkEnvironmentReceipt {
    pub fn new(
        availability_reason_code: u16,
        adapter: Option<GpuBackendProvenanceSave>,
    ) -> Result<Self, GpuBenchmarkError> {
        let mut r = Self {
            schema_version: GPU_CLOSED_LOOP_BENCHMARK_SCHEMA,
            availability_reason_code,
            adapter_identity_digest_or_zero: adapter_identity_or_zero(adapter.as_ref())?,
            adapter,
            environment_digest: [0; 4],
        };
        r.environment_digest = r.recompute_digest()?;
        r.validate()?;
        Ok(r)
    }

    pub fn recompute_digest(&self) -> Result<[u64; 4], GpuBenchmarkError> {
        canonical_struct_digest(ENVIRONMENT_DOMAIN, self, "environment_digest")
    }

    pub fn validate(&self) -> Result<(), GpuBenchmarkError> {
        let expected_id = adapter_identity_or_zero(self.adapter.as_ref())?;
        if let Some(a) = &self.adapter {
            a.validate()?;
        }
        let code_ok = if self.adapter.is_none() {
            matches!(
                self.availability_reason_code,
                GPU_BENCHMARK_UNAVAILABLE_NO_ADAPTER | GPU_BENCHMARK_UNAVAILABLE_REQUIRED_CAPABILITY
            )
        } else {
            matches!(
                self.availability_reason_code,
                0 | GPU_BENCHMARK_UNAVAILABLE_REQUIRED_CAPABILITY | GPU_BENCHMARK_UNAVAILABLE_ADMISSION
            )
        };
        if self.schema_version != GPU_CLOSED_LOOP_BENCHMARK_SCHEMA
            || self.adapter_identity_digest_or_zero != expected_id
            || self.environment_digest != self.recompute_digest()?
            || !code_ok
        {
            return Err(GpuBenchmarkError::Contract("benchmark environment receipt is inconsistent"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuClosedLoopBenchmarkRow {
    pub schema_version: u16,
    pub class_id_raw: u16,
    pub sensor_profile_id_raw: u16,
    pub sensor_profile_schema: u16,
    pub sensory_abi_raw: u16,
    pub population: u32,
    pub fixture_seed: u64,
    pub phenotype_hash: PhenotypeHash,
    pub phenotype_manifest: PhenotypeEvidenceManifest,
    pub phenotype_manifest_digest: [u64; 4],
    pub capacity_digest: [u64; 4],
    pub runtime_profile_digest: [u64; 4],
    pub activity_policy_digest: [u64; 4],
    pub protocol_digest: [u64; 4],
    pub target_p95_ns: u64,
    pub measured_p95_ns: Option<u64>,
    pub timestamp_period_ns_q24: u64,
    pub raw_inference_timestamp_ticks: Vec<u64>,
    pub raw_plasticity_timestamp_ticks: Vec<u64>,
    pub raw_neural_tick_ns: Vec<u64>,
    pub environment: GpuBenchmarkEnvironmentReceipt,
    pub admission: Option<GpuAdmissionReceipt>,
    pub gpu_selections: u64,
    pub executed_actions: u64,
    pub sealed_patches: u64,
    pub learning_commits: u64,
    pub distinct_selected_families: u16,
    pub active_synapses: u32,
    pub status: GpuBenchmarkStatus,
    pub row_digest: [u64; 4],
}

impl GpuClosedLoopBenchmarkRow {
    pub fn recompute_row_digest(&self) -> Result<[u64; 4], GpuBenchmarkError> {
        canonical_struct_digest(ROW_DOMAIN, self, "row_digest")
    }

    pub fn seal_digest(&mut self) -> Result<(), GpuBenchmarkError> {
        self.row_digest = self.recompute_row_digest()?;
        Ok(())
    }

    pub fn validate(
        &self,
        protocol: &GpuClosedLoopBenchmarkProtocolV1,
        target: &GpuPerformanceTargetRowV1,
    ) -> Result<(), GpuBenchmarkError> {
        let capacity = BrainCapacityClass::production_for_id(BrainClassId(self.class_id_raw))?;
        let profile = SensorProfile::try_from_raw(self.sensor_profile_id_raw)?;
        let expected_samples = usize::try_from(protocol.measured_ticks)
            .map_err(|_| GpuBenchmarkError::Contract("sample count does not fit usize"))?;
        let expected_events = u64::from(protocol.measured_ticks)
            .checked_mul(u64::from(self.population))
            .ok_or(GpuBenchmarkError::Contract("benchmark event count overflow"))?;
        self.phenotype_manifest.validate_for_capacity(&capacity)?;
        self.environment.validate()?;
        if self.schema_version != GPU_CLOSED_LOOP_BENCHMARK_SCHEMA
            || self.population == 0
            || self.sensor_profile_schema != SchemaVersions::current_for(SchemaKind::SensorProfile).raw()
            || self.sensory_abi_raw != SchemaVersions::CURRENT.sensory_abi.raw()
            || self.phenotype_manifest.phenotype_sensor_profile_raw != profile.raw()
            || self.phenotype_hash != self.phenotype_manifest.phenotype_hash
            || self.phenotype_manifest_digest != self.phenotype_manifest.manifest_digest
            || self.capacity_digest != capacity.canonical_digest()
            || self.phenotype_manifest.capacity_digest != self.capacity_digest
            || self.runtime_profile_digest == [0; 4]
            || (self.activity_policy_digest != BrainActivityPolicyV1::production_current().policy_digest
                && self.activity_policy_digest != BrainActivityPolicyV1::production_v1().policy_digest)
            || self.protocol_digest != protocol.protocol_digest
            || self.fixture_seed != protocol.row_seed(self.class_id_raw, self.sensor_profile_id_raw, self.population)
            || target.key() != self.key()
            || target.target_p95_ns != self.target_p95_ns
            || self.target_p95_ns == 0
            || self.active_synapses == 0
            || self.row_digest != self.recompute_row_digest()?
        {
            return Err(GpuBenchmarkError::Contract("benchmark row identity is inconsistent"));
        }

        if let Some(adm) = &self.admission {
            adm.validate_contract()?;
            adm.runtime.validate_for(capacity.execution())?;
            let adapter = self
                .environment
                .adapter
                .as_ref()
                .ok_or(GpuBenchmarkError::Contract("benchmark admission has no observed adapter"))?;
            if adm.runtime.profile_digest != self.runtime_profile_digest
                || adm.runtime.adapter_limits_digest != adapter.adapter_limits_digest
                || adm.runtime.required_features_digest()? != adapter.required_features_digest
                || adm.runtime.required_limits_digest_for(capacity.execution())? != adapter.required_limits_digest
            {
                return Err(GpuBenchmarkError::Contract(
                    "benchmark admission disagrees with adapter or runtime profile",
                ));
            }
        }

        match self.status {
            GpuBenchmarkStatus::Completed | GpuBenchmarkStatus::Missed => {
                let adm = self
                    .admission
                    .as_ref()
                    .ok_or(GpuBenchmarkError::Contract("executed benchmark row has no admission receipt"))?;
                if self.environment.availability_reason_code != 0
                    || self.environment.adapter.is_none()
                    || self.timestamp_period_ns_q24 == 0
                    || self.raw_inference_timestamp_ticks.len() != expected_samples
                    || self.raw_plasticity_timestamp_ticks.len() != expected_samples
                    || self.raw_neural_tick_ns.len() != expected_samples
                    || self.gpu_selections != expected_events
                    || self.executed_actions != expected_events
                    || self.sealed_patches != expected_events
                    || self.learning_commits == 0
                    || self.learning_commits > self.sealed_patches
                    || self.distinct_selected_families < 2
                    || adm.live_brains != self.population
                {
                    return Err(GpuBenchmarkError::Contract("executed benchmark row did not prove causal work"));
                }
                let mut converted = convert_raw_tick_ns(
                    &self.raw_inference_timestamp_ticks,
                    &self.raw_plasticity_timestamp_ticks,
                    self.timestamp_period_ns_q24,
                )?;
                if converted != self.raw_neural_tick_ns {
                    return Err(GpuBenchmarkError::Contract(
                        "raw timestamp samples do not reproduce neural tick samples",
                    ));
                }
                let measured = nearest_rank_p95(&mut converted)?;
                if self.measured_p95_ns != Some(measured)
                    || (self.status == GpuBenchmarkStatus::Completed) != (measured <= self.target_p95_ns)
                    || (self.status == GpuBenchmarkStatus::Missed) != (measured > self.target_p95_ns)
                {
                    return Err(GpuBenchmarkError::Contract("benchmark status does not derive from measured p95"));
                }
            }
            GpuBenchmarkStatus::Unavailable { reason_code } => {
                if !matches!(
                    reason_code,
                    GPU_BENCHMARK_UNAVAILABLE_NO_ADAPTER
                        | GPU_BENCHMARK_UNAVAILABLE_REQUIRED_CAPABILITY
                        | GPU_BENCHMARK_UNAVAILABLE_ADMISSION
                ) || self.environment.availability_reason_code != reason_code
                    || self.measured_p95_ns.is_some()
                    || self.timestamp_period_ns_q24 != 0
                    || !self.raw_inference_timestamp_ticks.is_empty()
                    || !self.raw_plasticity_timestamp_ticks.is_empty()
                    || !self.raw_neural_tick_ns.is_empty()
                    || (self.gpu_selections
                        | self.executed_actions
                        | self.sealed_patches
                        | self.learning_commits
                        | u64::from(self.distinct_selected_families))
                        != 0
                    || (reason_code == GPU_BENCHMARK_UNAVAILABLE_NO_ADAPTER
                        && (self.environment.adapter.is_some() || self.admission.is_some()))
                    || (reason_code == GPU_BENCHMARK_UNAVAILABLE_REQUIRED_CAPABILITY && self.admission.is_some())
                    || (reason_code == GPU_BENCHMARK_UNAVAILABLE_ADMISSION && self.environment.adapter.is_none())
                {
                    return Err(GpuBenchmarkError::Contract("unavailable benchmark row forges executed evidence"));
                }
                if self.admission.as_ref().is_some_and(|a| a.live_brains >= self.population) {
                    return Err(GpuBenchmarkError::Contract(
                        "admission-unavailable row contains a successful admission",
                    ));
                }
            }
        }
        Ok(())
    }

    pub const fn key(&self) -> (u16, u16, u32) {
        (self.class_id_raw, self.sensor_profile_id_raw, self.population)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuClosedLoopBenchmarkManifest {
    pub schema_version: u16,
    pub git_commit: String,
    pub source_tree_digest: String,
    pub adapter: Option<GpuBackendProvenanceSave>,
    pub adapter_identity_digest_or_zero: [u64; 4],
    pub protocol: GpuClosedLoopBenchmarkProtocolV1,
    pub rows: Vec<GpuClosedLoopBenchmarkRow>,
    pub manifest_digest: [u64; 4],
}

impl GpuClosedLoopBenchmarkManifest {
    pub fn recompute_manifest_digest(&self) -> Result<[u64; 4], GpuBenchmarkError> {
        canonical_struct_digest(MANIFEST_DOMAIN, self, "manifest_digest")
    }

    pub fn seal_digest(&mut self) -> Result<(), GpuBenchmarkError> {
        self.manifest_digest = self.recompute_manifest_digest()?;
        Ok(())
    }

    pub fn validate(&self, targets: &GpuPerformanceTargetsV1) -> Result<(), GpuBenchmarkError> {
        targets.validate()?;
        if !self.protocol.is_canonical() {
            return Err(GpuBenchmarkError::Contract("benchmark protocol is not canonical"));
        }
        if self.schema_version != GPU_CLOSED_LOOP_BENCHMARK_SCHEMA
            || !is_lower_hex_oid(&self.git_commit)
            || !is_lower_hex_oid(&self.source_tree_digest)
            || self.rows.is_empty()
            || self.manifest_digest != self.recompute_manifest_digest()?
        {
            return Err(GpuBenchmarkError::Contract("benchmark manifest header is inconsistent"));
        }
        let manifest_id = adapter_identity_or_zero(self.adapter.as_ref())?;
        if self.adapter_identity_digest_or_zero != manifest_id {
            return Err(GpuBenchmarkError::Contract("benchmark manifest adapter digest is inconsistent"));
        }
        if let Some(a) = &self.adapter {
            a.validate()?;
        }

        let (mut keys, mut observed) = (BTreeSet::new(), None);
        for row in &self.rows {
            let target = targets
                .rows
                .iter()
                .find(|t| t.key() == row.key())
                .ok_or(GpuBenchmarkError::Contract("benchmark row has no matching target"))?;
            if !keys.insert(row.key()) {
                return Err(GpuBenchmarkError::Contract("benchmark rows are duplicated"));
            }
            row.validate(&self.protocol, target)?;
            if let Some(adapter) = &row.environment.adapter {
                let id = adapter_identity_digest(adapter)?;
                if observed.is_some_and(|exp| exp != id) {
                    return Err(GpuBenchmarkError::Contract("benchmark child rows used different adapters"));
                }
                observed = Some(id);
            }
        }
        if observed.unwrap_or([0; 4]) != manifest_id {
            return Err(GpuBenchmarkError::Contract("benchmark manifest adapter disagrees with child rows"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GpuPerformanceTargetRowV1 {
    pub class_id_raw: u16,
    pub sensor_profile_id_raw: u16,
    pub population: u32,
    pub target_p95_ns: u64,
}

impl GpuPerformanceTargetRowV1 {
    pub const fn key(self) -> (u16, u16, u32) {
        (self.class_id_raw, self.sensor_profile_id_raw, self.population)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuPerformanceTargetsV1 {
    pub schema_version: u16,
    pub protocol_digest: [u64; 4],
    pub rows: Vec<GpuPerformanceTargetRowV1>,
    pub targets_digest: [u64; 4],
}

impl GpuPerformanceTargetsV1 {
    pub fn recompute_digest(&self) -> Result<[u64; 4], GpuBenchmarkError> {
        canonical_struct_digest(TARGETS_DOMAIN, self, "targets_digest")
    }

    pub fn seal_digest(&mut self) -> Result<(), GpuBenchmarkError> {
        self.targets_digest = self.recompute_digest()?;
        Ok(())
    }

    pub fn validate(&self) -> Result<(), GpuBenchmarkError> {
        if self.schema_version != GPU_CLOSED_LOOP_BENCHMARK_SCHEMA
            || self.protocol_digest != GpuClosedLoopBenchmarkProtocolV1::canonical().protocol_digest
            || self.rows.is_empty()
            || self.targets_digest != self.recompute_digest()?
        {
            return Err(GpuBenchmarkError::Contract("performance target header or digest is invalid"));
        }
        let mut keys = BTreeSet::new();
        for r in &self.rows {
            BrainCapacityClass::production_for_id(BrainClassId(r.class_id_raw))?;
            SensorProfile::try_from_raw(r.sensor_profile_id_raw)?;
            if r.population == 0 || r.population > 500 || r.target_p95_ns == 0 || !keys.insert(r.key()) {
                return Err(GpuBenchmarkError::Contract("invalid or duplicate performance target"));
            }
        }
        Ok(())
    }
}

pub fn canonical_performance_targets_v1() -> GpuPerformanceTargetsV1 {
    let pops = [1_u32, 10, 50, 100, 250, 500];
    let classes = [
        (BrainCapacityClass::N512_ID.raw(), [4_u64, 8, 16, 32, 80, 160]),
        (BrainCapacityClass::N1024_ID.raw(), [6_u64, 12, 32, 64, 160, 320]),
        (BrainCapacityClass::N2048_ID.raw(), [8_u64, 16, 64, 128, 320, 640]),
    ];
    let mut rows = Vec::with_capacity(36);
    for (class_id_raw, ms) in classes {
        for profile in [SensorProfile::PrivilegedAffordanceV1, SensorProfile::GroundedObjectSlotsV1] {
            for (population, target_ms) in pops.into_iter().zip(ms) {
                rows.push(GpuPerformanceTargetRowV1 {
                    class_id_raw,
                    sensor_profile_id_raw: profile.raw(),
                    population,
                    target_p95_ns: target_ms * 1_000_000,
                });
            }
        }
    }
    rows.sort_unstable();
    let mut targets = GpuPerformanceTargetsV1 {
        schema_version: GPU_CLOSED_LOOP_BENCHMARK_SCHEMA,
        protocol_digest: GpuClosedLoopBenchmarkProtocolV1::canonical().protocol_digest,
        rows,
        targets_digest: [0; 4],
    };
    targets.targets_digest = targets.recompute_digest().expect("the static benchmark target table is canonical JSON");
    targets
}

pub fn load_performance_targets(path: impl AsRef<Path>) -> Result<GpuPerformanceTargetsV1, GpuBenchmarkError> {
    let targets: GpuPerformanceTargetsV1 = serde_json::from_slice(&fs::read(path)?)?;
    targets.validate()?;
    Ok(targets)
}

pub fn load_benchmark_manifest(
    path: impl AsRef<Path>,
    targets: &GpuPerformanceTargetsV1,
) -> Result<GpuClosedLoopBenchmarkManifest, GpuBenchmarkError> {
    let manifest: GpuClosedLoopBenchmarkManifest = serde_json::from_slice(&fs::read(path)?)?;
    manifest.validate(targets)?;
    Ok(manifest)
}

pub fn run_single_benchmark_row(
    target: GpuPerformanceTargetRowV1,
) -> Result<GpuClosedLoopBenchmarkRow, GpuBenchmarkError> {
    let protocol = GpuClosedLoopBenchmarkProtocolV1::canonical();
    let capacity = BrainCapacityClass::production_for_id(BrainClassId(target.class_id_raw))?;
    let options = GpuClosedLoopBenchmarkTrialOptions {
        capacity,
        sensor_profile: SensorProfile::try_from_raw(target.sensor_profile_id_raw)?,
        population: target.population,
        fixture_seed: protocol.row_seed(target.class_id_raw, target.sensor_profile_id_raw, target.population),
        warmup_ticks: protocol.warmup_ticks,
        measured_ticks: protocol.measured_ticks,
    };
    let phenotype = compile_gpu_closed_loop_benchmark_phenotype(options)
        .map_err(|e| GpuBenchmarkError::ContractDetail(e.to_string()))?;
    let runtime_profile_digest = alife_gpu_backend::GpuRuntimeProfile::production_v1().canonical_digest()?;
    let activity_policy_digest = BrainActivityPolicyV1::production_current().policy_digest;
    let base = |environment, admission, status| GpuClosedLoopBenchmarkRow {
        schema_version: GPU_CLOSED_LOOP_BENCHMARK_SCHEMA,
        class_id_raw: target.class_id_raw,
        sensor_profile_id_raw: target.sensor_profile_id_raw,
        sensor_profile_schema: SchemaVersions::current_for(SchemaKind::SensorProfile).raw(),
        sensory_abi_raw: SchemaVersions::CURRENT.sensory_abi.raw(),
        population: target.population,
        fixture_seed: options.fixture_seed,
        phenotype_hash: phenotype.manifest.phenotype_hash,
        phenotype_manifest: phenotype.manifest.clone(),
        phenotype_manifest_digest: phenotype.manifest.manifest_digest,
        capacity_digest: capacity.canonical_digest(),
        runtime_profile_digest,
        activity_policy_digest,
        protocol_digest: protocol.protocol_digest,
        target_p95_ns: target.target_p95_ns,
        measured_p95_ns: None,
        timestamp_period_ns_q24: 0,
        raw_inference_timestamp_ticks: Vec::new(),
        raw_plasticity_timestamp_ticks: Vec::new(),
        raw_neural_tick_ns: Vec::new(),
        environment,
        admission,
        gpu_selections: 0,
        executed_actions: 0,
        sealed_patches: 0,
        learning_commits: 0,
        distinct_selected_families: 0,
        active_synapses: phenotype.active_synapses,
        status,
        row_digest: [0; 4],
    };

    let mut row = match run_gpu_closed_loop_benchmark_trial(options) {
        Ok(t) => {
            if t.phenotype_manifest != phenotype.manifest
                || t.runtime_profile_digest != runtime_profile_digest
                || t.activity_policy_digest != activity_policy_digest
            {
                return Err(GpuBenchmarkError::Contract("runtime benchmark trial disagrees with compiled fixture"));
            }
            let env = GpuBenchmarkEnvironmentReceipt::new(0, Some(t.backend_provenance.clone()))?;
            let raw_ns = convert_raw_tick_ns(
                &t.raw_inference_timestamp_ticks,
                &t.raw_plasticity_timestamp_ticks,
                t.timestamp_period_ns_q24,
            )?;
            let measured = nearest_rank_p95(&mut raw_ns.clone())?;
            let status = if measured <= target.target_p95_ns {
                GpuBenchmarkStatus::Completed
            } else {
                GpuBenchmarkStatus::Missed
            };
            let mut row = base(env, Some(t.admission), status);
            row.measured_p95_ns = Some(measured);
            row.timestamp_period_ns_q24 = t.timestamp_period_ns_q24;
            row.raw_inference_timestamp_ticks = t.raw_inference_timestamp_ticks;
            row.raw_plasticity_timestamp_ticks = t.raw_plasticity_timestamp_ticks;
            row.raw_neural_tick_ns = raw_ns;
            row.gpu_selections = t.gpu_selections;
            row.executed_actions = t.executed_actions;
            row.sealed_patches = t.sealed_patches;
            row.learning_commits = t.learning_commits;
            row.distinct_selected_families = t.distinct_selected_families;
            row.active_synapses = t.active_synapses;
            row
        }
        Err(GpuClosedLoopBenchmarkTrialError::Unavailable(u)) => base(
            GpuBenchmarkEnvironmentReceipt::new(u.reason_code, u.adapter)?,
            u.admission,
            GpuBenchmarkStatus::Unavailable { reason_code: u.reason_code },
        ),
        Err(e) => return Err(GpuBenchmarkError::ContractDetail(e.to_string())),
    };
    row.seal_digest()?;
    row.validate(&protocol, &target)?;
    Ok(row)
}

pub fn nearest_rank_p95(samples: &mut [u64]) -> Result<u64, GpuBenchmarkError> {
    if samples.len() != GPU_CLOSED_LOOP_BENCHMARK_MEASURED_TICKS as usize {
        return Err(GpuBenchmarkError::Contract("p95 requires exactly 1024 measured samples"));
    }
    samples.sort_unstable();
    Ok(samples[GPU_CLOSED_LOOP_BENCHMARK_P95_INDEX])
}

pub fn timestamp_ticks_to_ns(delta_ticks: u64, period_q24: u64) -> Result<u64, GpuBenchmarkError> {
    if delta_ticks == 0 || period_q24 == 0 {
        return Err(GpuBenchmarkError::Contract("timestamp sample is zero"));
    }
    let rounded = u128::from(delta_ticks)
        .checked_mul(u128::from(period_q24))
        .and_then(|v| v.checked_add(1_u128 << 23))
        .ok_or(GpuBenchmarkError::Contract("timestamp conversion overflow"))?
        >> 24;
    u64::try_from(rounded).map_err(|_| GpuBenchmarkError::Contract("timestamp conversion exceeds u64"))
}

pub fn adapter_identity_digest(a: &GpuBackendProvenanceSave) -> Result<[u64; 4], GpuBenchmarkError> {
    a.validate()?;
    let mut d = CanonicalDigestBuilder::new(ADAPTER_IDENTITY_DOMAIN);
    d.write_u16(a.schema_version);
    d.write_u16(a.backend_api_raw);
    d.write_u32(a.vendor_id);
    d.write_u32(a.device_id);
    d.write_u16(a.backend_version_major);
    d.write_u16(a.backend_version_minor);
    d.write_u16(a.backend_version_patch);
    for words in [a.driver_digest, a.available_features_digest, a.adapter_limits_digest] {
        for w in words {
            d.write_u64(w);
        }
    }
    Ok(d.finish256())
}

pub fn is_lower_hex_oid(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn canonical_struct_digest<T: Serialize>(
    domain: &[u8],
    value: &T,
    excluded: &str,
) -> Result<[u64; 4], GpuBenchmarkError> {
    let mut val = serde_json::to_value(value)?;
    val.as_object_mut()
        .ok_or(GpuBenchmarkError::Contract("canonical digest requires a struct"))?
        .remove(excluded)
        .ok_or(GpuBenchmarkError::Contract("canonical digest exclusion field is missing"))?;
    let mut d = CanonicalDigestBuilder::new(domain);
    encode_json_value(&mut d, &val)?;
    Ok(d.finish256())
}

fn encode_json_value(d: &mut CanonicalDigestBuilder, value: &Value) -> Result<(), GpuBenchmarkError> {
    match value {
        Value::Null => d.write_u8(0),
        Value::Bool(v) => {
            d.write_u8(1);
            d.write_bool(*v);
        }
        Value::Number(v) => {
            d.write_u8(2);
            if let Some(u) = v.as_u64() {
                d.write_u8(0);
                d.write_u64(u);
            } else if let Some(i) = v.as_i64() {
                d.write_u8(1);
                d.write_u64(i as u64);
            } else {
                return Err(GpuBenchmarkError::Contract("canonical benchmark evidence cannot contain JSON floats"));
            }
        }
        Value::String(s) => {
            d.write_u8(3);
            d.write_utf8(s);
        }
        Value::Array(arr) => {
            d.write_u8(4);
            d.write_sequence_len(arr.len());
            for v in arr {
                encode_json_value(d, v)?;
            }
        }
        Value::Object(map) => {
            d.write_u8(5);
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_unstable_by(|l, r| l.0.cmp(r.0));
            d.write_sequence_len(entries.len());
            for (k, v) in entries {
                d.write_utf8(k);
                encode_json_value(d, v)?;
            }
        }
    }
    Ok(())
}
