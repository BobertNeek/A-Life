//! Controlled R83 Standard2048 brain-architecture mutation experiment harness.
//!
//! Preserves all 32,768 immutable foundation weights, biochemical genetics,
//! body/development/reproduction/predisposition chromosomes, and inherited
//! germline birth semantics (never living-agent snapshot replication).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use alife_core::{
    ActionCandidateCreditProfileV1, BrainCapacityClass, BrainPhenotype, BrainScaleTier, ContinuousLocus,
    CreatureGenome, CreaturePhenotype, DecoderHeadKind, DecoderLifetimeRatePolicyV1, MemoryBankConfig,
    NeuralAllocationV1, NeuralThrottleLevel, OrganismId, PhenotypeCompiler, PhenotypeCompilerInputs, Tick,
};
use alife_gpu_backend::{
    GpuClosedLoopBackend, GpuDevelopmentalPlasticity, GpuLiveTopologyCheckpointV1, GpuRuntimeProfile,
    GpuV11CausalState,
};
use alife_runtime::canonical_preparation::{
    attention_selection_policy_for, foundation_construction_development, predictor_for_phenotype,
    sleep_consolidation_config_for,
};
use alife_world::{
    create_canonical_new_game_with_n2048_germline, persistence::PortableSaveFile, CanonicalNewGame,
    CanonicalNewGameConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    generational_survivor::{
        build_cohort_world, load_checkpoint_germline, CohortTracker, ExecutionBackendMode, GenerationalHabitat,
        GenerationalSurvivorConfig, GenerationalSurvivorReport, LoadedCheckpointGermline,
    },
    GpuLiveBrainRuntime, GpuLiveNoProgressReason, GpuLiveTickOutcome,
};

pub const EXPERIMENT_SCHEMA: &str = "alife.r83_arch_mutation_experiment.v1";
pub const EXPERIMENT_SCHEMA_VERSION: u16 = 1;

type DynResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantSpec {
    pub id: String,
    pub domain: String,
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub edits: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariantBuildStatus {
    Control,
    ExpressedChanged,
    ClampedExpressed,
    UnchangedNeutral,
    InvalidConstruction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizedPhenotypeSnapshot {
    pub phenotype_hash: String,
    pub foundation_weight_count: usize,
    pub inherited_dendritic_branches_template: usize,
    pub inherited_sparse_edges_template: usize,
    pub realized_dendritic_branches: usize,
    pub realized_sparse_edges: usize,
    pub withdrawn_recurrent_synapses: usize,
    pub active_recurrent_synapses: usize,
    pub encoder_assignment_count: usize,
    pub plasticity_enabled_recurrent_count: usize,
    pub mean_recurrent_alpha: f32,
    pub mean_recurrent_receptor_lr: f32,
    pub allocation_sensory: i16,
    pub allocation_association: i16,
    pub allocation_working_context: i16,
    pub allocation_recurrent_edges: i16,
    pub episodic_capacity: u32,
    pub memory_candidate_bound: f32,
    pub attention_capacity: u8,
    pub active_concept_limit: u16,
    pub active_gap_limit: u8,
    pub predictor_capacity: u16,
    pub predictor_extra_components: usize,
    pub predictor_learning_rate: f32,
    pub motor_layout_schema: u16,
    pub motor_head_count: u8,
    pub motor_head_width: u16,
    pub factorized_motor_channels: String,
    pub grip_proprioception: bool,
    pub structural_candidate_budget: u16,
    pub structural_edit_budget: u8,
    pub structural_learning_rate: f32,
    pub attention_learning_rate: f32,
    pub concept_learning_rate: f32,
    pub motor_learning_rate: f32,
    pub sleep_trigger_threshold: f32,
    pub compiled_sleep_pressure_threshold: f32,
    pub sleep_replay_rate: f32,
    pub sleep_consolidation_rate: f32,
    pub effective_sleep_staging_rate: f32,
    pub learning_eligibility_decay: f32,
    pub learning_base_learning_rate: f32,
    pub learning_normalization_rate: f32,
    pub learning_sleep_replay_rate: f32,
    pub learning_fast_min: f32,
    pub learning_fast_max: f32,
    pub learning_sleep_staging_rate: f32,
    pub learning_sleep_weight_limit: f32,
    pub learning_sleep_fast_decay_rate: f32,
    pub learning_receptor_weights: [f32; 8],
    pub action_candidate_credit_profile: Option<String>,
    pub decoder_lifetime_rate_policy: Option<Value>,
    pub recurrent_layer_waking_rates: Vec<f32>,
    pub recurrent_layer_sleep_rates: Vec<f32>,
    pub vnext_config: Value,
    pub vnext_flags: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantAuditReport {
    pub id: String,
    pub domain: String,
    pub group: String,
    pub notes: String,
    pub edits: BTreeMap<String, Value>,
    pub status: VariantBuildStatus,
    pub build_error: Option<String>,
    pub clamps: Vec<String>,
    pub changed_fields: Vec<String>,
    pub foundation_weights_preserved: bool,
    pub non_brain_chromosomes_preserved: bool,
    pub inherited_template_preserved: bool,
    pub realized: Option<RealizedPhenotypeSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineManifest {
    pub schema: String,
    pub schema_version: u16,
    pub checkpoint_sha256: String,
    pub policy_version: u64,
    pub sensor_profile: String,
    pub germline_source: String,
    pub donor_brain_loci: Value,
    pub realized: RealizedPhenotypeSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MilestoneSnapshot {
    pub tick: u64,
    pub alive_total: usize,
    pub dead_total: usize,
    pub gen1_alive: usize,
    pub gen2_born: usize,
    pub gen2_alive: usize,
    pub gen2_matured: usize,
    pub gen3_born: usize,
    pub gen3_alive: usize,
    pub meals_eaten: u64,
    pub eggs_laid: u64,
    pub eggs_hatched: u64,
    pub conceptions: u64,
    pub sleep_ticks: u64,
    pub starvation_deaths: usize,
    pub final_edible_foods: usize,
    pub premature_reproductive_drive_any: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuPressureTelemetry {
    pub controlled_gpu_time_ns: Option<u64>,
    pub normal_gpu_timing: bool,
    pub organism_decision_ticks: u64,
    pub throttle_full_count: u64,
    pub throttle_reduced_count: u64,
    pub throttle_essential_only_count: u64,
    pub gpu_time_bucket_nonzero_count: u64,
    pub atp_bucket_nonzero_count: u64,
    pub heap_bucket_nonzero_count: u64,
    pub mean_reported_gpu_time_ns: f64,
    pub max_reported_gpu_time_ns: u64,
    pub mean_microsteps: f64,
    pub microstep_histogram: BTreeMap<u32, u64>,
    pub mean_atp_before: f64,
    pub min_atp_before: f64,
    pub mean_atp_debit: f64,
    pub total_learning_updates: u64,
    pub total_memory_updates: u64,
    pub total_topology_updates: u64,
    pub total_rejected_actions: u64,
    pub peak_logical_heap_bytes: u64,
    pub ticks_per_second: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentTrialReport {
    pub schema: String,
    pub schema_version: u16,
    pub variant_id: String,
    pub domain: String,
    pub group: String,
    pub edits: BTreeMap<String, Value>,
    pub audit: VariantAuditReport,
    pub gpu_telemetry: GpuPressureTelemetry,
    pub milestones: Vec<MilestoneSnapshot>,
    pub survivor: GenerationalSurvivorReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialJobSpec {
    pub variant: VariantSpec,
    pub seed: u64,
    pub ticks: u64,
    #[serde(default = "default_founders")]
    pub founders: u16,
    #[serde(default = "default_true")]
    pub mutations_disabled: bool,
    #[serde(default)]
    pub controlled_gpu_time_ns: Option<u64>,
    #[serde(default)]
    pub snapshot_ticks: Vec<u64>,
    pub out_path: PathBuf,
}

fn default_founders() -> u16 {
    4
}

fn default_true() -> bool {
    true
}

struct CompiledVariant {
    donor: CreatureGenome,
    inputs: PhenotypeCompilerInputs,
    #[allow(dead_code)]
    expressed: CreaturePhenotype,
    brain: BrainPhenotype,
    state: GpuV11CausalState,
    upload: GpuLiveTopologyCheckpointV1,
    raw_allocation: NeuralAllocationV1,
    snapshot: RealizedPhenotypeSnapshot,
}

pub struct R83GermlineFixture {
    checkpoint_path: PathBuf,
    loaded: LoadedCheckpointGermline,
    base_donor: CreatureGenome,
    base_compiled: CompiledVariant,
}

impl R83GermlineFixture {
    pub fn load(checkpoint_path: &Path) -> DynResult<Self> {
        let mut cfg = GenerationalSurvivorConfig::new(checkpoint_path.to_path_buf());
        cfg.founders = 2;
        cfg.mutations_disabled = true;
        cfg.seed = 21419;
        cfg.habitat = GenerationalHabitat::Island;
        let loaded = load_checkpoint_germline(checkpoint_path)?;
        let game = build_cohort_world(&cfg, &loaded)?;
        let base_donor = game
            .world
            .organism_registry()
            .get(OrganismId(1))
            .ok_or("missing canonical founder 1")?
            .genome()
            .clone();
        let base_compiled = compile_newborn(&loaded, base_donor.clone())?;
        Ok(Self { checkpoint_path: checkpoint_path.to_path_buf(), loaded, base_donor, base_compiled })
    }

    pub fn checkpoint_sha256(&self) -> &str {
        &self.loaded.sha256
    }

    pub fn baseline_manifest(&self) -> DynResult<BaselineManifest> {
        let b = &self.base_donor.brain;
        let c = &b.construction;
        let donor_brain_loci = json!({
            "sensory_lobe_ratio": b.sensory_lobe_ratio,
            "association_lobe_ratio": b.association_lobe_ratio,
            "working_memory_ratio": b.working_memory_ratio,
            "connectivity_density": b.connectivity_density,
            "plasticity": b.plasticity,
            "receptor_sensitivity": b.receptor_sensitivity,
            "genetic_weight_variation": b.genetic_weight_variation,
            "n2048_germline_branches": c.n2048_germline_branches,
            "episodic_capacity_log2": c.episodic_capacity_log2,
            "maternal_architecture": c.maternal_architecture,
            "paternal_architecture": c.paternal_architecture,
            "maternal_learning": c.maternal_learning,
            "paternal_learning": c.paternal_learning,
            "inherited_vnext_config": c.inherited_wiring.as_ref().map(|w| w.vnext_config),
        });
        Ok(BaselineManifest {
            schema: EXPERIMENT_SCHEMA.to_string(),
            schema_version: EXPERIMENT_SCHEMA_VERSION,
            checkpoint_sha256: self.loaded.sha256.clone(),
            policy_version: self.loaded.policy_version,
            sensor_profile: format!("{:?}", self.loaded.sensor_profile),
            germline_source: self.loaded.germline_source.to_string(),
            donor_brain_loci,
            realized: self.base_compiled.snapshot.clone(),
        })
    }

    pub fn audit_variant(&self, spec: &VariantSpec) -> VariantAuditReport {
        match self.compile_and_verify_variant(spec) {
            Ok((compiled, clamps, foundation_ok, non_brain_ok, template_ok)) => {
                let changed_fields = diff_snapshots(&self.base_compiled.snapshot, &compiled.snapshot);
                let status = if spec.edits.is_empty() {
                    VariantBuildStatus::Control
                } else if changed_fields.is_empty() {
                    VariantBuildStatus::UnchangedNeutral
                } else if !clamps.is_empty() {
                    VariantBuildStatus::ClampedExpressed
                } else {
                    VariantBuildStatus::ExpressedChanged
                };
                VariantAuditReport {
                    id: spec.id.clone(),
                    domain: spec.domain.clone(),
                    group: spec.group.clone(),
                    notes: spec.notes.clone(),
                    edits: spec.edits.clone(),
                    status,
                    build_error: None,
                    clamps,
                    changed_fields,
                    foundation_weights_preserved: foundation_ok,
                    non_brain_chromosomes_preserved: non_brain_ok,
                    inherited_template_preserved: template_ok,
                    realized: Some(compiled.snapshot),
                }
            }
            Err(err) => VariantAuditReport {
                id: spec.id.clone(),
                domain: spec.domain.clone(),
                group: spec.group.clone(),
                notes: spec.notes.clone(),
                edits: spec.edits.clone(),
                status: VariantBuildStatus::InvalidConstruction,
                build_error: Some(err.to_string()),
                clamps: Vec::new(),
                changed_fields: Vec::new(),
                foundation_weights_preserved: false,
                non_brain_chromosomes_preserved: false,
                inherited_template_preserved: false,
                realized: None,
            },
        }
    }

    fn compile_and_verify_variant(
        &self,
        spec: &VariantSpec,
    ) -> DynResult<(CompiledVariant, Vec<String>, bool, bool, bool)> {
        let edited_donor = apply_brain_architecture_edits(self.base_donor.clone(), &spec.edits)?;
        let non_brain_ok = edited_donor.body == self.base_donor.body
            && edited_donor.chemistry == self.base_donor.chemistry
            && edited_donor.development == self.base_donor.development
            && edited_donor.reproduction == self.base_donor.reproduction
            && edited_donor.predisposition == self.base_donor.predisposition;
        if !non_brain_ok {
            return Err("non-brain chromosome was unexpectedly modified".into());
        }
        let compiled = compile_newborn(&self.loaded, edited_donor)?;
        let foundation_ok = self.base_compiled.upload.genetic_weight_bits == compiled.upload.genetic_weight_bits
            && self.base_compiled.upload.source_indices == compiled.upload.source_indices;
        if !foundation_ok {
            return Err("foundation genetic weights or source indices diverged from R83".into());
        }
        let base_wiring = self
            .base_donor
            .brain
            .construction
            .inherited_wiring
            .as_deref()
            .ok_or("missing base inherited wiring")?;
        let base_branches = base_wiring.dendritic_branches.branches();
        let compiled_branches = compiled.state.dendritic_branches().branches();
        let branches_preserved = compiled_branches.len() >= base_branches.len()
            && base_branches.iter().all(|prior| compiled_branches.iter().any(|b| b == prior));
        let edges_preserved = base_wiring.vnext_sparse_edges.iter().all(|prior| {
            compiled
                .state
                .vnext_sparse_edges()
                .iter()
                .any(|e| e == prior && e.weight.to_bits() == prior.weight.to_bits())
        });
        let template_ok = if spec.edits.keys().any(|k| k.starts_with("vnext.")) {
            branches_preserved && edges_preserved
        } else {
            compiled.brain.cognitive_architecture().inherited_wiring() == Some(base_wiring)
                && branches_preserved
                && edges_preserved
        };
        if !template_ok {
            return Err("inherited germline template branches or sparse edges were lost".into());
        }

        // Verify canonical world admission (4 founders on natural Island) succeeds.
        let mut world_cfg = CanonicalNewGameConfig::phase3(21419, 4)?;
        world_cfg.brain_class = BrainScaleTier::Standard2048;
        world_cfg.sensor_profile = self.loaded.sensor_profile;
        let wiring = compiled.donor.brain.construction.inherited_wiring.as_deref();
        let mut game = create_canonical_new_game_with_n2048_germline(
            &world_cfg,
            &compiled.inputs,
            Some(&compiled.donor),
            wiring,
        )?;
        game.world.enable_island_v2_for_new_game()?;
        game.world.disable_island_offspring_mutations()?;
        game.world.validate_organism_bindings()?;

        // Detect clamping between requested alleles and realized phenotype.
        let mut clamps = Vec::new();
        let req_arch = compiled.donor.brain.construction.maternal_architecture;
        let real_arch = compiled.brain.cognitive_architecture();
        if req_arch.dendritic_branch_capacity() != real_arch.dendritic_branch_capacity() {
            clamps.push(format!(
                "dendritic_branch_capacity: requested {} -> realized {} (inherited template floor {})",
                req_arch.dendritic_branch_capacity(),
                real_arch.dendritic_branch_capacity(),
                compiled.snapshot.inherited_dendritic_branches_template
            ));
        }
        if req_arch.motor_head_width() != real_arch.motor_head_width() {
            clamps.push(format!(
                "motor_head_width: requested {} -> realized {} (motor planning area 224 / {} heads or 1024 sparse-edge budget)",
                req_arch.motor_head_width(),
                real_arch.motor_head_width(),
                real_arch.motor_head_count()
            ));
        }
        let real_alloc = real_arch.allocation();
        if compiled.raw_allocation.sensory != real_alloc.sensory {
            clamps.push(format!(
                "allocation.sensory: requested {} -> realized {} (1024 sparse-edge slot budget)",
                compiled.raw_allocation.sensory, real_alloc.sensory
            ));
        }
        if compiled.raw_allocation.association != real_alloc.association {
            clamps.push(format!(
                "allocation.association: requested {} -> realized {} (1024 sparse-edge slot budget)",
                compiled.raw_allocation.association, real_alloc.association
            ));
        }
        if compiled.raw_allocation.working_context != real_alloc.working_context {
            clamps.push(format!(
                "allocation.working_context: requested {} -> realized {} (1024 sparse-edge slot budget)",
                compiled.raw_allocation.working_context, real_alloc.working_context
            ));
        }
        if compiled.raw_allocation.recurrent_edges != real_alloc.recurrent_edges {
            clamps.push(format!(
                "allocation.recurrent_edges: requested {} -> realized {} (1024 sparse-edge slot budget)",
                compiled.raw_allocation.recurrent_edges, real_alloc.recurrent_edges
            ));
        }
        Ok((compiled, clamps, foundation_ok, non_brain_ok, template_ok))
    }

    pub fn run_island_trial(&self, job: &TrialJobSpec) -> DynResult<ExperimentTrialReport> {
        let audit = self.audit_variant(&job.variant);
        if audit.status == VariantBuildStatus::InvalidConstruction {
            return Err(format!(
                "refusing to run invalid construction variant '{}': {}",
                job.variant.id,
                audit.build_error.as_deref().unwrap_or("unknown")
            )
            .into());
        }
        let (compiled, _, _, _, _) = self.compile_and_verify_variant(&job.variant)?;
        let mut config = GenerationalSurvivorConfig::new(self.checkpoint_path.clone());
        config.founders = job.founders;
        config.ticks = job.ticks;
        config.seed = job.seed;
        config.habitat = GenerationalHabitat::Island;
        config.natural_supplies = true;
        config.mutations_disabled = job.mutations_disabled;
        config.adult_founders = false;
        config.hatch_limit = None; // Default natural Island hatch limit (24).
        config.backend = ExecutionBackendMode::GpuAuthoritative;

        let mut world_config = CanonicalNewGameConfig::phase3(config.seed, config.founders)?;
        world_config.brain_class = BrainScaleTier::Standard2048;
        world_config.sensor_profile = self.loaded.sensor_profile;
        let wiring = compiled.donor.brain.construction.inherited_wiring.as_deref();
        let mut game: CanonicalNewGame = create_canonical_new_game_with_n2048_germline(
            &world_config,
            &compiled.inputs,
            Some(&compiled.donor),
            wiring,
        )?;
        game.world.enable_island_v2_for_new_game()?;
        if config.mutations_disabled {
            game.world.disable_island_offspring_mutations()?;
        }
        game.world.validate_organism_bindings()?;

        let started = Instant::now();
        let profile = GpuRuntimeProfile::production_v1();
        let backend = GpuClosedLoopBackend::new_required(profile)?;
        let archive_dir = alife_storage::TemporaryDirectory::new()?;
        let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
            backend,
            game.world,
            config.seed,
            BrainScaleTier::Standard2048,
            self.loaded.sensor_profile,
            alife_archive::LineageLibraryConfig::profile_default(archive_dir.path()),
            format!("r83-arch-{}-{}", job.variant.id, config.seed),
            alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
        )?;
        runtime.disable_semantic_prior();
        if let Some(ns) = job.controlled_gpu_time_ns {
            runtime.set_controlled_gpu_pressure(ns, 0, profile.logical_neural_heap_budget_bytes);
        }
        let hardware = serde_json::to_value(runtime.live_hardware_receipt())?;

        // Attach durable checkpoint boundary (required for sleep consolidation journals).
        let assets = archive_dir.path().join("world-assets");
        fs::create_dir(&assets)?;
        let save = archive_dir.path().join("world.json");
        let mut settings = alife_world::RuntimeConfig::deterministic_default(config.seed, BrainScaleTier::Standard2048);
        settings.features.gpu_backend_enabled = true;
        let mut creatures = game.creatures;
        for creature in &mut creatures {
            let body = runtime
                .live_world()
                .organism_registry()
                .get(creature.organism_id)
                .ok_or("missing cohort founder")?
                .biochemistry();
            creature.development_tick = body.development.last_update_tick;
            creature.mind.tick = body.tick;
            creature.mind.homeostasis = body.homeostasis;
        }
        let base = PortableSaveFile::from_headless_world(
            format!("r83-arch-{}-{}", job.variant.id, config.seed),
            runtime.live_world(),
            settings,
            alife_world::AssetManifest::empty(),
            creatures,
        )?;
        runtime.attach_durable_checkpoint_boundary(&save, &assets, base)?;
        let exact = runtime.capture_portable_checkpoint()?;
        crate::GpuDurableSaveManifest::publish_snapshot(&save, &assets, &exact)?;
        runtime.rebind_durable_checkpoint_boundary(&save, &assets, &exact)?;

        let mut tracker = CohortTracker::new(runtime.live_world());
        let snapshot_set: BTreeSet<u64> = job.snapshot_ticks.iter().copied().collect();
        let mut milestones = Vec::new();
        let mut ticks_executed = 0u64;

        // GPU pressure & work accumulators.
        let mut decision_ticks = 0u64;
        let mut throttle_full = 0u64;
        let mut throttle_reduced = 0u64;
        let mut throttle_essential = 0u64;
        let mut gpu_time_bucket_nonzero = 0u64;
        let mut atp_bucket_nonzero = 0u64;
        let mut heap_bucket_nonzero = 0u64;
        let mut gpu_time_ns_sum = 0u128;
        let mut gpu_time_ns_max = 0u64;
        let mut microstep_sum = 0u64;
        let mut microstep_hist: BTreeMap<u32, u64> = BTreeMap::new();
        let mut atp_before_sum = 0.0f64;
        let mut atp_before_min = 1.0f64;
        let mut atp_debit_sum = 0.0f64;
        let mut total_learning_updates = 0u64;
        let mut total_memory_updates = 0u64;
        let mut total_topology_updates = 0u64;
        let mut total_rejected_actions = 0u64;
        let mut peak_logical_heap_bytes = 0u64;

        for _ in 0..config.ticks {
            tracker.provision_island(runtime.world_mut(), true)?;
            let timeout = Duration::from_secs(60);
            let deadline = Instant::now() + timeout;
            let outcome = loop {
                match runtime.survivor_tick_outcome() {
                    pending @ Ok(GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending)) => {
                        if Instant::now() >= deadline {
                            break pending;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    result => break result,
                }
            };
            match outcome {
                Ok(GpuLiveTickOutcome::Progressed(summaries)) => {
                    ticks_executed += 1;
                    for s in &summaries {
                        total_learning_updates = total_learning_updates.saturating_add(u64::from(s.learning_updates));
                        total_memory_updates = total_memory_updates.saturating_add(u64::from(s.memory_updates));
                        total_topology_updates = total_topology_updates.saturating_add(u64::from(s.topology_updates));
                        total_rejected_actions =
                            total_rejected_actions.saturating_add(u64::from(s.invalid_or_rejected_action_count));
                    }
                    for d in runtime.last_throttle_decisions() {
                        match d.level {
                            NeuralThrottleLevel::Full => throttle_full += 1,
                            NeuralThrottleLevel::Reduced => throttle_reduced += 1,
                            NeuralThrottleLevel::EssentialOnly => throttle_essential += 1,
                        }
                        if d.pressure.completed_gpu_time_bucket > 0 {
                            gpu_time_bucket_nonzero += 1;
                        }
                        if d.pressure.brain_atp_bucket > 0 {
                            atp_bucket_nonzero += 1;
                        }
                        if d.pressure.neural_heap_pressure_bucket > 0 {
                            heap_bucket_nonzero += 1;
                        }
                        gpu_time_ns_sum += u128::from(d.pressure.completed_gpu_time_ns);
                        gpu_time_ns_max = gpu_time_ns_max.max(d.pressure.completed_gpu_time_ns);
                    }
                    for w in runtime.last_activity_work_receipts() {
                        decision_ticks += 1;
                        microstep_sum += u64::from(w.counters.microsteps);
                        *microstep_hist.entry(w.counters.microsteps).or_insert(0) += 1;
                        let atp_b = f64::from(w.atp_before_q16) / 65535.0;
                        let atp_d = f64::from(w.atp_debit_q16) / 65535.0;
                        atp_before_sum += atp_b;
                        if atp_b < atp_before_min {
                            atp_before_min = atp_b;
                        }
                        atp_debit_sum += atp_d;
                    }
                    peak_logical_heap_bytes =
                        peak_logical_heap_bytes.max(runtime.admission_receipt().logical_committed_bytes);

                    tracker.observe_tick(runtime.live_world(), &summaries);
                    tracker.observe_retirements(|id| runtime.foundation_terminal_biology(id));

                    if snapshot_set.contains(&ticks_executed) {
                        milestones.push(capture_milestone(
                            &tracker,
                            &config,
                            &self.loaded,
                            runtime.live_world(),
                            &hardware,
                            ticks_executed,
                            started.elapsed().as_secs_f64(),
                        ));
                    }
                }
                Ok(GpuLiveTickOutcome::NoProgress(reason)) => {
                    tracker.runtime_errors.push(format!("GPU tick made no progress: {reason:?}"));
                    break;
                }
                Err(error) => {
                    tracker.runtime_errors.push(format!("GPU tick error at tick {ticks_executed}: {error}"));
                    break;
                }
            }
            if tracker.is_extinct() || !tracker.runtime_errors.is_empty() {
                break;
            }
        }

        if let Err(error) = runtime.live_world().validate_organism_bindings() {
            tracker.runtime_errors.push(format!("final organism binding validation failed: {error}"));
        }

        let elapsed = started.elapsed().as_secs_f64();
        let survivor = tracker.finalize(&config, &self.loaded, runtime.live_world(), hardware, ticks_executed, elapsed);

        let denom = decision_ticks.max(1) as f64;
        let throttle_denom = (throttle_full + throttle_reduced + throttle_essential).max(1) as f64;
        let gpu_telemetry = GpuPressureTelemetry {
            controlled_gpu_time_ns: job.controlled_gpu_time_ns,
            normal_gpu_timing: job.controlled_gpu_time_ns.is_none(),
            organism_decision_ticks: decision_ticks,
            throttle_full_count: throttle_full,
            throttle_reduced_count: throttle_reduced,
            throttle_essential_only_count: throttle_essential,
            gpu_time_bucket_nonzero_count: gpu_time_bucket_nonzero,
            atp_bucket_nonzero_count: atp_bucket_nonzero,
            heap_bucket_nonzero_count: heap_bucket_nonzero,
            mean_reported_gpu_time_ns: (gpu_time_ns_sum as f64) / throttle_denom,
            max_reported_gpu_time_ns: gpu_time_ns_max,
            mean_microsteps: (microstep_sum as f64) / denom,
            microstep_histogram: microstep_hist,
            mean_atp_before: if decision_ticks > 0 { atp_before_sum / denom } else { 0.0 },
            min_atp_before: if decision_ticks > 0 { atp_before_min } else { 0.0 },
            mean_atp_debit: if decision_ticks > 0 { atp_debit_sum / denom } else { 0.0 },
            total_learning_updates,
            total_memory_updates,
            total_topology_updates,
            total_rejected_actions,
            peak_logical_heap_bytes,
            ticks_per_second: if elapsed > 0.0 { ticks_executed as f64 / elapsed } else { 0.0 },
        };

        Ok(ExperimentTrialReport {
            schema: EXPERIMENT_SCHEMA.to_string(),
            schema_version: EXPERIMENT_SCHEMA_VERSION,
            variant_id: job.variant.id.clone(),
            domain: job.variant.domain.clone(),
            group: job.variant.group.clone(),
            edits: job.variant.edits.clone(),
            audit,
            gpu_telemetry,
            milestones,
            survivor,
        })
    }
}

fn capture_milestone(
    tracker: &CohortTracker,
    config: &GenerationalSurvivorConfig,
    loaded: &LoadedCheckpointGermline,
    world: &alife_world::HeadlessWorld,
    hardware: &Value,
    tick: u64,
    elapsed: f64,
) -> MilestoneSnapshot {
    let report = tracker.finalize(config, loaded, world, hardware.clone(), tick, elapsed);
    let gen1_alive = report.generations.by_generation.iter().find(|g| g.generation == 1).map_or(0, |g| g.alive_at_end);
    let gen2_alive = report.generations.by_generation.iter().find(|g| g.generation == 2).map_or(0, |g| g.alive_at_end);
    let gen3_alive = report.generations.by_generation.iter().find(|g| g.generation == 3).map_or(0, |g| g.alive_at_end);
    let premature = report.individuals.values().any(|i| i.premature_reproductive_drive);
    MilestoneSnapshot {
        tick,
        alive_total: report.generations.alive_at_end,
        dead_total: report.generations.dead_at_end,
        gen1_alive,
        gen2_born: report.generations.gen2_born,
        gen2_alive,
        gen2_matured: report.generations.gen2_matured,
        gen3_born: report.generations.gen3_born,
        gen3_alive,
        meals_eaten: report.survival_and_physiology.meals_eaten,
        eggs_laid: report.survival_and_physiology.eggs_laid,
        eggs_hatched: report.survival_and_physiology.eggs_hatched,
        conceptions: report.survival_and_physiology.mating_events,
        sleep_ticks: report.survival_and_physiology.sleep_ticks,
        starvation_deaths: report.survival_and_physiology.cause_of_death.starvation,
        final_edible_foods: report.ecology.final_edible_foods,
        premature_reproductive_drive_any: premature,
    }
}

fn parse_continuous_locus(value: &Value) -> DynResult<ContinuousLocus> {
    if let Some(v) = value.as_f64() {
        return Ok(ContinuousLocus::mean(v as f32, v as f32)?);
    }
    if let Some(obj) = value.as_object() {
        let m = obj.get("maternal").and_then(Value::as_f64).ok_or("missing maternal float")? as f32;
        let p = obj.get("paternal").and_then(Value::as_f64).ok_or("missing paternal float")? as f32;
        return Ok(ContinuousLocus::mean(m, p)?);
    }
    Err(format!("invalid continuous locus value: {value}").into())
}

pub fn apply_brain_architecture_edits(
    mut genome: CreatureGenome,
    edits: &BTreeMap<String, Value>,
) -> DynResult<CreatureGenome> {
    if edits.is_empty() {
        return Ok(genome);
    }
    let genes = &mut genome.brain;
    let c = &mut genes.construction;
    let mut architecture = c.maternal_architecture;
    let mut learning = c.maternal_learning;
    let mut arch_wire = serde_json::to_value(architecture)?;
    let mut arch_wire_modified = false;
    let mut learning_wire = serde_json::to_value(learning)?;
    let mut learning_wire_modified = false;

    // 1. Apply motor_layout first so subsequent motor_head_count / extensions compose cleanly.
    if let Some(layout_val) = edits.get("motor_layout") {
        let layout = layout_val.as_str().ok_or("motor_layout must be a string: v1|v2|v3")?;
        let heads = edits
            .get("motor_head_count")
            .and_then(Value::as_u64)
            .map(|v| v as u8)
            .unwrap_or_else(|| architecture.motor_head_count());
        architecture = match layout {
            "v1" => architecture,
            "v2" => architecture.with_independent_orientation_v2(heads)?,
            "v3" => architecture.with_grounded_orientation_v3(heads)?,
            other => return Err(format!("unsupported motor_layout '{other}'").into()),
        };
        arch_wire = serde_json::to_value(architecture)?;
    }

    // 2. Apply all other edits in deterministic order.
    let mut pending_memory_bound: Option<f32> = None;
    let mut pending_grip = false;
    let mut pending_credit_profile: Option<ActionCandidateCreditProfileV1> = None;
    let mut pending_decoder_policy: Option<Option<DecoderLifetimeRatePolicyV1>> = None;

    for (name, value) in edits {
        match name.as_str() {
            "motor_layout" => {}
            "sensory_lobe_ratio" => genes.sensory_lobe_ratio = parse_continuous_locus(value)?,
            "association_lobe_ratio" => genes.association_lobe_ratio = parse_continuous_locus(value)?,
            "working_memory_ratio" => genes.working_memory_ratio = parse_continuous_locus(value)?,
            "connectivity_density" => genes.connectivity_density = parse_continuous_locus(value)?,
            "plasticity" => genes.plasticity = parse_continuous_locus(value)?,
            "receptor_sensitivity" => genes.receptor_sensitivity = parse_continuous_locus(value)?,
            "genetic_weight_variation" => genes.genetic_weight_variation = parse_continuous_locus(value)?,
            "episodic_capacity" => {
                let cap = value.as_u64().ok_or("episodic_capacity must be integer")?;
                c.set_episodic_capacity(u32::try_from(cap)?)?;
            }
            "memory_candidate_bound" => {
                pending_memory_bound = Some(value.as_f64().ok_or("memory_candidate_bound must be float")? as f32);
            }
            "grip_proprioception" => {
                let flag = value.as_bool().ok_or("grip_proprioception must be bool")?;
                if flag {
                    pending_grip = true;
                }
            }
            "action_candidate_credit_profile" => {
                let profile = match value.as_str().ok_or("credit profile must be string")? {
                    "SignedConsequences" => ActionCandidateCreditProfileV1::SignedConsequences,
                    "SignedChoiceReadouts" => ActionCandidateCreditProfileV1::SignedChoiceReadouts,
                    other => return Err(format!("unsupported action_candidate_credit_profile '{other}'").into()),
                };
                pending_credit_profile = Some(profile);
            }
            "decoder_lifetime_rate_policy" => {
                if value.is_null() {
                    pending_decoder_policy = Some(None);
                } else if let Some(scale) = value.as_f64() {
                    let p = DecoderLifetimeRatePolicyV1::default()
                        .with_head_scale(DecoderHeadKind::ActionCandidate, scale as f32)?;
                    pending_decoder_policy = Some(Some(p));
                } else if let Some(obj) = value.as_object() {
                    let mut p = DecoderLifetimeRatePolicyV1::default();
                    for (k, v) in obj {
                        let s = v.as_f64().ok_or("decoder scale must be float")? as f32;
                        let head = match k.as_str() {
                            "action_candidate" => DecoderHeadKind::ActionCandidate,
                            "memory_context" => DecoderHeadKind::MemoryContext,
                            "speech_payload" => DecoderHeadKind::SpeechPayload,
                            "cognitive_context" => DecoderHeadKind::CognitiveContext,
                            other => return Err(format!("unknown decoder head '{other}'").into()),
                        };
                        p = p.with_head_scale(head, s)?;
                    }
                    pending_decoder_policy = Some(Some(p));
                } else {
                    return Err("invalid decoder_lifetime_rate_policy value".into());
                }
            }
            key if key.starts_with("learning.") => {
                let field = &key["learning.".len()..];
                let slot = learning_wire
                    .get_mut(field)
                    .ok_or_else(|| format!("unknown PlasticityGenomeParameters field '{field}'"))?;
                *slot = value.clone();
                learning_wire_modified = true;
            }
            key if key.starts_with("receptor.") => {
                let lane: usize = key["receptor.".len()..].parse()?;
                if lane >= 8 {
                    return Err(format!("receptor lane {lane} out of range 0..8").into());
                }
                learning_wire["receptor_profile"][lane] = value.clone();
                learning_wire_modified = true;
            }
            key if key.starts_with("vnext.") => {
                let field = &key["vnext.".len()..];
                let wiring = c.inherited_wiring.as_deref_mut().ok_or("missing inherited_wiring for vnext edit")?;
                let mut vnext_wire = serde_json::to_value(wiring.vnext_config)?;
                let slot =
                    vnext_wire.get_mut(field).ok_or_else(|| format!("unknown VNextNeuralConfig field '{field}'"))?;
                *slot = value.clone();
                wiring.vnext_config = serde_json::from_value(vnext_wire)?;
            }
            field => {
                let slot = arch_wire
                    .get_mut(field)
                    .ok_or_else(|| format!("unknown or forbidden edit key '{field}' (only brain architecture loci allowed)"))?;
                *slot = value.clone();
                arch_wire_modified = true;
            }
        }
    }

    if arch_wire_modified {
        architecture = serde_json::from_value(arch_wire)?;
    }
    if let Some(bound) = pending_memory_bound {
        architecture = architecture.with_memory_candidate_bound_v4(bound)?;
    }
    if pending_grip {
        architecture = architecture.with_grip_proprioception_v5()?;
    }
    if learning_wire_modified {
        learning = serde_json::from_value(learning_wire)?;
    }
    if let Some(profile) = pending_credit_profile {
        learning = learning.with_action_candidate_credit_profile(profile)?;
    }
    if let Some(policy) = pending_decoder_policy {
        learning = learning.with_decoder_lifetime_rate_policy(policy)?;
    }

    c.maternal_architecture = architecture;
    c.paternal_architecture = architecture;
    c.maternal_learning = learning;
    c.paternal_learning = learning;
    Ok(genome)
}

fn compile_newborn(loaded: &LoadedCheckpointGermline, donor: CreatureGenome) -> DynResult<CompiledVariant> {
    let raw_allocation = donor.brain.neural_allocation()?;
    let donor = donor.bind_newborn_foundation()?;
    let expressed = donor.express()?;
    let development = expressed.development_state_at(Tick::ZERO)?;
    let construction =
        foundation_construction_development(&expressed.brain_genome, &BrainCapacityClass::n2048(), &development)?;
    let asset = donor
        .n2048_foundation_candidate
        .clone()
        .ok_or("missing n2048_foundation_candidate on donor")?;
    let reference = loaded
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or("missing reference N2048 asset")?;
    if asset.weights().len() != reference.weights().len()
        || !asset.weights().iter().zip(reference.weights()).all(|(a, b)| a.to_bits() == b.to_bits())
    {
        return Err("foundation weights diverged before compile".into());
    }
    let (brain, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(expressed.brain_genome.clone(), construction, asset)?;
    let state = GpuV11CausalState::for_phenotype(&brain)?;
    let upload = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&brain, state.checkpoint())?;
    let snapshot = snapshot_realized_phenotype(&donor, &expressed, &brain, &state, &upload)?;
    Ok(CompiledVariant { donor, inputs, expressed, brain, state, upload, raw_allocation, snapshot })
}

fn snapshot_realized_phenotype(
    donor: &CreatureGenome,
    expressed: &CreaturePhenotype,
    brain: &BrainPhenotype,
    state: &GpuV11CausalState,
    upload: &GpuLiveTopologyCheckpointV1,
) -> DynResult<RealizedPhenotypeSnapshot> {
    let plan = brain.cognitive_architecture();
    let alloc = plan.allocation();
    let learning = expressed.brain_genome.plasticity_parameters();
    let sleep_cfg = sleep_consolidation_config_for(brain)?;
    let mut rates = GpuDevelopmentalPlasticity::default();
    rates.update(brain, &expressed.development_state_at(Tick::ZERO)?, learning)?;
    let waking_rates: Vec<f32> =
        brain.projections().iter().map(|p| rates.effective_rate(0.001, Some(p.route_index()), 1)).collect();
    let sleep_rates: Vec<f32> =
        brain.projections().iter().map(|p| rates.effective_rate(0.001, Some(p.route_index()), 2)).collect();

    let receptors = brain.plasticity_receptors();
    let mut plasticity_enabled_recurrent_count = 0usize;
    let mut recurrent_alpha_sum = 0.0f64;
    let mut recurrent_lr_sum = 0.0f64;
    let mut recurrent_total = 0usize;
    for s in brain.synapses() {
        if matches!(s.kind(), alife_core::CompiledSynapseKind::Recurrent) {
            recurrent_total += 1;
            recurrent_alpha_sum += f64::from(s.alpha());
            let r = &receptors[s.receptor_index() as usize];
            recurrent_lr_sum += f64::from(r.learning_rate());
            if r.is_delta_enabled() {
                plasticity_enabled_recurrent_count += 1;
            }
        }
    }
    let mean_recurrent_alpha = if recurrent_total > 0 { (recurrent_alpha_sum / recurrent_total as f64) as f32 } else { 0.0 };
    let mean_recurrent_receptor_lr = if recurrent_total > 0 { (recurrent_lr_sum / recurrent_total as f64) as f32 } else { 0.0 };
    let withdrawn_recurrent_synapses = upload
        .synapse_learning_metadata_words
        .as_chunks::<8>()
        .0
        .iter()
        .filter(|r| r[7] != 0)
        .count();
    let total_recurrent = brain
        .synapses()
        .iter()
        .filter(|s| matches!(s.kind(), alife_core::CompiledSynapseKind::Recurrent))
        .count();
    let template = donor.brain.construction.inherited_wiring.as_deref();
    let inherited_dendritic_branches_template = template.map_or(0, |w| w.dendritic_branches.branches().len());
    let inherited_sparse_edges_template = template.map_or(0, |w| w.vnext_sparse_edges.len());
    let vnext_cfg = state.vnext_config();
    let vnext_flags = vnext_cfg.flags_u32(!state.vnext_sparse_edges().is_empty());

    Ok(RealizedPhenotypeSnapshot {
        phenotype_hash: format!("{:016x?}", brain.phenotype_hash()),
        foundation_weight_count: upload.genetic_weight_bits.len(),
        inherited_dendritic_branches_template,
        inherited_sparse_edges_template,
        realized_dendritic_branches: state.dendritic_branches().branches().len(),
        realized_sparse_edges: state.vnext_sparse_edges().len(),
        withdrawn_recurrent_synapses,
        active_recurrent_synapses: total_recurrent.saturating_sub(withdrawn_recurrent_synapses),
        encoder_assignment_count: brain.sensor_encoder().assignments().len(),
        plasticity_enabled_recurrent_count,
        mean_recurrent_alpha,
        mean_recurrent_receptor_lr,
        allocation_sensory: alloc.sensory,
        allocation_association: alloc.association,
        allocation_working_context: alloc.working_context,
        allocation_recurrent_edges: alloc.recurrent_edges,
        episodic_capacity: MemoryBankConfig::for_newborn(brain)?.capacity as u32,
        memory_candidate_bound: brain
            .candidate_decoder()
            .memory_channel()
            .map_or(0.0, |m| m.max_candidate_gain()),
        attention_capacity: attention_selection_policy_for(brain).requested_focal_count as u8,
        active_concept_limit: plan.active_concept_limit(),
        active_gap_limit: plan.active_gap_limit(),
        predictor_capacity: plan.predictor_capacity(),
        predictor_extra_components: usize::from(predictor_for_phenotype(brain)?.extra_components()),
        predictor_learning_rate: plan.predictor_learning_rate(),
        motor_layout_schema: plan.motor_layout_schema_version(),
        motor_head_count: plan.motor_head_count(),
        motor_head_width: plan.motor_head_width(),
        factorized_motor_channels: format!("{:?}", brain.candidate_decoder().factorized_motor_channels(brain)?),
        grip_proprioception: plan.grip_proprioception(),
        structural_candidate_budget: plan.structural_candidate_budget(),
        structural_edit_budget: plan.structural_edit_budget(),
        structural_learning_rate: plan.structural_learning_gain(),
        attention_learning_rate: plan.attention_learning_rate(),
        concept_learning_rate: plan.concept_learning_rate(),
        motor_learning_rate: plan.motor_learning_rate(),
        sleep_trigger_threshold: plan.sleep_trigger_threshold(),
        compiled_sleep_pressure_threshold: sleep_cfg.sleep_pressure_threshold.raw(),
        sleep_replay_rate: plan.sleep_replay_rate(),
        sleep_consolidation_rate: plan.sleep_consolidation_rate(),
        effective_sleep_staging_rate: brain.effective_sleep_staging_rate(),
        learning_eligibility_decay: learning.eligibility_decay(),
        learning_base_learning_rate: learning.base_learning_rate(),
        learning_normalization_rate: learning.normalization_rate(),
        learning_sleep_replay_rate: learning.sleep_replay_rate(),
        learning_fast_min: learning.fast_bounds().0,
        learning_fast_max: learning.fast_bounds().1,
        learning_sleep_staging_rate: learning.sleep_staging_rate(),
        learning_sleep_weight_limit: learning.sleep_weight_limit(),
        learning_sleep_fast_decay_rate: learning.sleep_fast_decay_rate(),
        learning_receptor_weights: *learning.receptor_profile().weights(),
        action_candidate_credit_profile: learning.action_candidate_credit_profile().map(|p| format!("{p:?}")),
        decoder_lifetime_rate_policy: learning
            .decoder_lifetime_rate_policy()
            .map(|p| serde_json::to_value(p).unwrap_or(Value::Null)),
        recurrent_layer_waking_rates: waking_rates,
        recurrent_layer_sleep_rates: sleep_rates,
        vnext_config: serde_json::to_value(vnext_cfg)?,
        vnext_flags,
    })
}

fn diff_snapshots(base: &RealizedPhenotypeSnapshot, other: &RealizedPhenotypeSnapshot) -> Vec<String> {
    let a = serde_json::to_value(base).unwrap_or(Value::Null);
    let b = serde_json::to_value(other).unwrap_or(Value::Null);
    let mut changed = Vec::new();
    if let (Some(oa), Some(ob)) = (a.as_object(), b.as_object()) {
        for (k, va) in oa {
            if k == "phenotype_hash" {
                continue;
            }
            if ob.get(k) != Some(va) {
                changed.push(k.clone());
            }
        }
    }
    changed
}

pub fn write_json_atomic(path: &Path, value: &impl Serialize) -> DynResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let body = serde_json::to_string_pretty(value)?;
    fs::write(&tmp, format!("{body}\n"))?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forbidden_non_brain_edit_is_rejected() {
        let mut edits = BTreeMap::new();
        edits.insert("hunger_threshold".to_string(), json!(0.9));
        let foundation = alife_core::FoundationGeneticIdentity::new(1, 1, 1, BrainCapacityClass::N2048_ID).unwrap();
        let genome = CreatureGenome::early_mammal_founder(42, foundation).unwrap();
        let err = apply_brain_architecture_edits(genome, &edits).unwrap_err();
        assert!(err.to_string().contains("unknown or forbidden edit key"));
    }

    #[test]
    fn continuous_locus_parses_scalar_and_heterozygote() {
        let homo = parse_continuous_locus(&json!(0.8)).unwrap();
        assert_eq!(homo.maternal, 0.8);
        assert_eq!(homo.paternal, 0.8);
        let het = parse_continuous_locus(&json!({"maternal": 0.2, "paternal": 0.9})).unwrap();
        assert_eq!(het.maternal, 0.2);
        assert_eq!(het.paternal, 0.9);
    }
}
