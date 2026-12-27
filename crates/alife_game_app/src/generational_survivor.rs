//! Real-checkpoint Multi-Creature Generational Survivor Loop graduation harness.
//!
//! Runs a founding cohort of `N2048` organisms loaded from any saved
//! `.alife-checkpoint` (`CurrentTrainingCheckpointV1`) in a real `HeadlessWorld`
//! (`island` or `gardens`) with zero teacher intervention, zero chemical clamps,
//! and real reproduction / egg hatching / maturation / mortality / genetic drift
//! accounting.
//!
//! Default execution is GPU-authoritative via `GpuLiveBrainRuntime`. Opt-in CPU
//! execution (`ExecutionBackendMode::CpuOptIn`, behind feature `cpu-training`)
//! preserves real neural and learning semantics and labels all outputs explicitly
//! as CPU results.

#[cfg(feature = "hot-weight-workbench")]
pub mod breed_island;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[cfg(test)]
use alife_core::FoundationWeightAsset;
use alife_core::{
    dendritic::InheritedNeuralWiring, ActionKind, BrainScaleTier, CreaturePhenotype, GenomeId, PassiveBodyUpkeepPolicy,
    PhenotypeCompilerInputs, SensorProfile, SleepPhase,
};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuLiveTopologyCheckpointV1, GpuRuntimeProfile};
use alife_training::CurrentTrainingCheckpointV1;
use alife_world::{
    create_canonical_new_game_with_n2048_germline, persistence::PortableSaveFile, ActionPhase, CanonicalNewGame,
    CanonicalNewGameConfig, EatFailureReason, FoodStage, FoodVariety, GripTransferKind, HeadlessActionIds,
    HeadlessWorld, OrganismLifecycle, WorldObject, WorldObjectKind,
};
use serde::{Deserialize, Serialize};

use crate::{GpuLiveBrainRuntime, GpuLiveNoProgressReason, GpuLiveTickOutcome, LiveBrainTickSummary};

mod learning;
pub use learning::{GpuLearningEvidence, IndividualLearning};

pub const GENERATIONAL_SURVIVOR_SCHEMA: &str = "alife.generational_survivor_graduation.v1";
pub const GENERATIONAL_SURVIVOR_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationalHabitat {
    Island,
    Gardens,
}

impl GenerationalHabitat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Island => "island",
            Self::Gardens => "gardens",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionBackendMode {
    GpuAuthoritative,
    CpuOptIn,
}

impl ExecutionBackendMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GpuAuthoritative => "gpu_authoritative",
            Self::CpuOptIn => "cpu_opt_in",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraduationThresholds {
    pub min_gen2_born: usize,
    pub min_gen2_matured: usize,
    pub min_gen3_born: usize,
    pub min_alive_at_end: usize,
    pub min_max_generation_reached: u32,
    pub require_ecology_sustained: bool,
    pub require_zero_errors: bool,
}

impl Default for GraduationThresholds {
    fn default() -> Self {
        Self {
            min_gen2_born: 2,
            min_gen2_matured: 1,
            min_gen3_born: 1,
            min_alive_at_end: 2,
            min_max_generation_reached: 3,
            require_ecology_sustained: true,
            require_zero_errors: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationalSurvivorConfig {
    pub checkpoint_path: PathBuf,
    /// Fresh request directory for a supervisor to decide whether to keep waiting.
    pub stall_control: Option<PathBuf>,
    pub adult_founders: bool,
    pub natural_supplies: bool,
    pub mutations_disabled: bool,
    pub guided_evolution: bool,
    pub observe_learning: bool,
    pub hatch_limit: Option<u8>,
    pub founders: u16,
    pub ticks: u64,
    pub seed: u64,
    pub habitat: GenerationalHabitat,
    pub backend: ExecutionBackendMode,
    pub thresholds: GraduationThresholds,
}

impl GenerationalSurvivorConfig {
    fn eligible_for_graduation(&self, world: &HeadlessWorld) -> bool {
        !self.adult_founders
            && !self.guided_evolution
            && world.guided_evolution_stats().is_none()
            && world.island_hatch_limit().is_none_or(|limit| limit == alife_world::DEFAULT_ISLAND_HATCH_LIMIT)
    }

    fn validate_hatch_limit(&self) -> Result<(), String> {
        if let Some(limit) = self.hatch_limit {
            if self.habitat != GenerationalHabitat::Island {
                return Err("--hatch-limit requires the Island habitat".into());
            }
            if limit > alife_world::MAX_ISLAND_HATCH_LIMIT {
                return Err(format!(
                    "--hatch-limit must be in 0..={}, got {limit}",
                    alife_world::MAX_ISLAND_HATCH_LIMIT
                ));
            }
        }
        Ok(())
    }

    pub fn new(checkpoint_path: PathBuf) -> Self {
        Self {
            checkpoint_path,
            stall_control: None,
            adult_founders: false,
            natural_supplies: false,
            mutations_disabled: false,
            guided_evolution: false,
            observe_learning: false,
            hatch_limit: None,
            founders: 4,
            ticks: 6_000,
            seed: 2_026_120_901,
            habitat: GenerationalHabitat::Island,
            backend: ExecutionBackendMode::GpuAuthoritative,
            thresholds: GraduationThresholds::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GermlineV11Summary {
    pub restored: bool,
    pub source: String,
    pub dendritic_branch_count: usize,
    pub vnext_sparse_edge_count: usize,
    pub vnext_flags: u32,
    pub kv_scratchpad_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerGenerationCounts {
    pub generation: u32,
    pub born: usize,
    pub alive_at_end: usize,
    pub dead_at_end: usize,
    pub reached_puberty: usize,
    pub matured_adult: usize,
    pub distinct_lineages: usize,
    pub total_mutations: usize,
    /// Subset of total_mutations recorded at birth. Absent from older reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kin_scent_mutations: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationCounts {
    pub gen1_founders: usize,
    pub gen2_born: usize,
    pub gen2_reached_puberty: usize,
    pub gen2_matured: usize,
    pub gen3_born: usize,
    pub alive_at_end: usize,
    pub dead_at_end: usize,
    pub max_generation_reached: u32,
    pub by_generation: Vec<PerGenerationCounts>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CauseOfDeathBreakdown {
    pub starvation: usize,
    pub injury: usize,
    pub old_age: usize,
    pub unknown: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeathCause {
    Starvation,
    Injury,
    OldAge,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurvivalPhysiologyMetrics {
    pub median_lifespan_ticks: f64,
    pub mean_lifespan_ticks: f64,
    pub mean_completed_lifespan_ticks: Option<f64>,
    pub cause_of_death: CauseOfDeathBreakdown,
    pub meals_eaten: u64,
    pub rest_ticks: u64,
    pub sleep_ticks: u64,
    /// Successful conceptions. Undelivered pregnancies are separate from eggs.
    pub mating_events: u64,
    #[serde(default)]
    pub pregnancies_at_end: usize,
    pub eggs_laid: u64,
    pub eggs_hatched: u64,
    pub eggs_incubating_at_end: usize,
    pub mean_end_energy: Option<f64>,
    pub mean_end_health: Option<f64>,
    pub action_counts: BTreeMap<String, u64>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FounderAccess {
    pub hungry_ticks: u64,
    pub hungry_ticks_with_food: u64,
    pub ticks_without_toy: u64,
    pub meals_eaten: u64,
    pub last_meal_tick: Option<u64>,
    pub end_energy: f32,
    pub peak_hunger: f32,
    pub peak_loneliness: f32,
    pub puberty_tick: Option<u64>,
    pub peak_reproductive_drive: f32,
    pub adult_opportunity_ticks: u64,
    pub ready_ticks: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct IslandSupplies {
    pub food_replenishments: u64,
    pub toy_replenishments: u64,
    pub founder_access: BTreeMap<u64, FounderAccess>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcologySummary {
    #[serde(default)]
    pub island_supplies: Option<IslandSupplies>,
    pub initial_edible_foods: usize,
    pub final_edible_foods: usize,
    pub resources_regrown: u64,
    pub world_objects_at_end: usize,
    pub ecology_collapsed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TraitMeanStd {
    pub mean: f64,
    pub std: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationGeneticStats {
    pub generation: u32,
    pub organism_count: usize,
    pub distinct_lineages: usize,
    pub total_mutations: usize,
    /// Subset of total_mutations recorded at birth. Absent from older reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kin_scent_mutations: Option<usize>,
    pub chemistry: BTreeMap<String, TraitMeanStd>,
    pub predisposition: BTreeMap<String, TraitMeanStd>,
    pub body_and_reproduction: BTreeMap<String, TraitMeanStd>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraduationCriterionResult {
    pub name: String,
    pub passed: bool,
    pub actual: String,
    pub required: String,
    pub description: String,
}

/// Per-animal evidence. A meal, sleep and another meal must belong to the same life.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IndividualSurvival {
    pub hungry_ticks: u64,
    pub hungry_ticks_with_reachable_food: u64,
    pub failed_eat_attempts: u64,
    pub eat_failure_counts: BTreeMap<String, u64>,
    pub eat_pickups: u64,
    pub starved: bool,
    pub birth_tick: u64,
    pub death_tick: Option<u64>,
    pub generation: u32,
    pub meals: u64,
    pub first_meal_tick: Option<u64>,
    pub last_meal_tick: Option<u64>,
    pub slept_after_meal: bool,
    pub ate_after_sleep: bool,
    pub premature_reproductive_drive: bool,
    pub matured: bool,
    pub alive: bool,
}

impl IndividualSurvival {
    fn observe_meals(&mut self, tick: u64, meals: u64) {
        if meals > 0 {
            self.first_meal_tick.get_or_insert(tick);
            self.last_meal_tick = Some(tick);
            self.meals += meals;
            self.ate_after_sleep |= self.slept_after_meal;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationalSurvivorReport {
    pub schema: String,
    pub schema_version: u16,
    #[serde(default)]
    pub eat_interaction_protocol: Option<String>,
    pub execution_backend: String,
    pub hardware: serde_json::Value,
    pub checkpoint_path: String,
    pub checkpoint_sha256: String,
    pub policy_version: u64,
    pub sensor_profile: String,
    pub habitat: String,
    pub seed: u64,
    pub founders_requested: u16,
    #[serde(default)]
    pub adult_founders: bool,
    #[serde(default)]
    pub natural_supplies: bool,
    #[serde(default)]
    pub mutations_disabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guided_evolution_v1: Option<alife_world::GuidedEvolutionStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_learning_v1: Option<GpuLearningEvidence>,
    pub requested_hatch_limit: Option<u8>,
    pub effective_hatch_limit: Option<u8>,
    #[serde(default)]
    pub ticks_at_hatch_limit: u64,
    #[serde(default)]
    pub ticks_with_ready_eggs_at_limit: u64,
    #[serde(default)]
    pub peak_ready_eggs_at_limit: usize,
    #[serde(default)]
    pub individuals: BTreeMap<u64, IndividualSurvival>,
    pub ticks_requested: u64,
    pub ticks_executed: u64,
    pub extinct_at_tick: Option<u64>,
    pub elapsed_seconds: f64,
    pub germline_v11: GermlineV11Summary,
    pub generations: GenerationCounts,
    pub survival_and_physiology: SurvivalPhysiologyMetrics,
    pub ecology: EcologySummary,
    pub genetic_diversity_by_generation: Vec<GenerationGeneticStats>,
    pub runtime_errors: Vec<String>,
    pub graduation_passed: bool,
    pub thresholds: GraduationThresholds,
    pub criteria: Vec<GraduationCriterionResult>,
}

pub(crate) struct LoadedCheckpointGermline {
    pub(crate) sha256: String,
    pub(crate) policy_version: u64,
    pub(crate) compiler_inputs: PhenotypeCompilerInputs,
    pub(crate) sensor_profile: SensorProfile,
    pub(crate) germline_v11: Option<InheritedNeuralWiring>,
    pub(crate) germline_source: &'static str,
    pub(crate) donor: Option<alife_core::CreatureGenome>,
    #[cfg(feature = "cpu-training")]
    pub(crate) actor_config: alife_training::AdamWConfig,
}

struct OrganismTelemetry {
    generation: u32,
    birth_tick: u64,
    death_tick: Option<u64>,
    cause_of_death: Option<DeathCause>,
    reached_puberty: bool,
    matured_adult: bool,
    last_energy: f32,
    last_health: f32,
    last_injury: f32,
    reference_lifespan_ticks: u64,
    lineage_id: u64,
    mutation_count: usize,
    kin_scent_mutation_count: usize,
    phenotype: CreaturePhenotype,
}

impl OrganismTelemetry {
    fn record_death(&mut self, tick: u64, bio: &alife_core::BiochemistryState) {
        self.death_tick = Some(tick);
        self.cause_of_death = Some(classify_death_cause(
            bio.body.energy.min(self.last_energy),
            bio.body.health.min(self.last_health),
            bio.body.injury.max(self.last_injury),
            tick.saturating_sub(self.birth_tick),
            self.reference_lifespan_ticks,
        ));
    }
}

pub(crate) struct CohortTracker {
    pub(crate) individuals: BTreeMap<u64, IndividualSurvival>,
    supplies: Option<IslandSupplies>,
    placed_supplies: BTreeMap<(u64, bool), alife_core::WorldEntityId>,
    initial_edible_foods: usize,
    organisms: BTreeMap<u64, OrganismTelemetry>,
    genome_generations: BTreeMap<u64, u32>,
    ticks_at_hatch_limit: u64,
    ticks_with_ready_eggs_at_limit: u64,
    peak_ready_eggs_at_limit: usize,
    eggs_seen: BTreeSet<u64>,
    prev_eggs: BTreeSet<u64>,
    pub(crate) eggs_laid: u64,
    pub(crate) eggs_hatched: u64,
    pub(crate) conceptions: u64,
    pub(crate) meals_eaten: u64,
    pub(crate) rest_ticks: u64,
    pub(crate) sleep_ticks: u64,
    action_counts: BTreeMap<String, u64>,
    pub(crate) extinct_at_tick: Option<u64>,
    pub(crate) runtime_errors: Vec<String>,
}

fn is_edible_food(world: &HeadlessWorld, object: &WorldObject) -> bool {
    if object.kind != WorldObjectKind::Food || object.consumed || object.hazard_pain > 0.0 || object.nutrition <= 0.0 {
        return false;
    }
    if let Some(food) = world.island_food(object.id) {
        if matches!(food.stage, FoodStage::Spoiled | FoodStage::Composted)
            || matches!(food.variety, FoodVariety::SpoiledFood | FoodVariety::VenomPuffShroom)
        {
            return false;
        }
    }
    true
}

fn reached_maturity(record: &alife_world::WorldOrganismRecord, observed: alife_core::Tick) -> bool {
    let last_alive = record.lifecycle().death_tick().unwrap_or(observed);
    let age = last_alive.raw().saturating_sub(record.birth_tick().raw());
    age >= u64::from(record.phenotype().development.maturation_duration_ticks)
}

fn count_edible_foods(world: &HeadlessWorld) -> usize {
    world.object_snapshots().iter().filter(|obj| is_edible_food(world, obj)).count()
}

fn classify_death_cause(
    energy: f32,
    health: f32,
    injury: f32,
    age_ticks: u64,
    reference_lifespan_ticks: u64,
) -> DeathCause {
    if energy <= 0.0 {
        DeathCause::Starvation
    } else if health <= 0.0 {
        if injury > 0.35 {
            DeathCause::Injury
        } else if age_ticks >= reference_lifespan_ticks / 4 {
            DeathCause::OldAge
        } else {
            DeathCause::Injury
        }
    } else {
        DeathCause::Unknown
    }
}

fn mean_std(values: &[f64]) -> TraitMeanStd {
    if values.is_empty() {
        return TraitMeanStd { mean: 0.0, std: 0.0 };
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    TraitMeanStd { mean, std: var.sqrt() }
}

fn median_sorted(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

impl CohortTracker {
    pub(crate) fn new(world: &HeadlessWorld) -> Self {
        let mut tracker = Self {
            individuals: BTreeMap::new(),
            supplies: world.island_dressing_state().map(|_| IslandSupplies::default()),
            placed_supplies: BTreeMap::new(),
            initial_edible_foods: count_edible_foods(world),
            organisms: BTreeMap::new(),
            genome_generations: BTreeMap::new(),
            ticks_at_hatch_limit: 0,
            ticks_with_ready_eggs_at_limit: 0,
            peak_ready_eggs_at_limit: 0,
            eggs_seen: BTreeSet::new(),
            prev_eggs: BTreeSet::new(),
            eggs_laid: 0,
            eggs_hatched: 0,
            conceptions: 0,
            meals_eaten: 0,
            rest_ticks: 0,
            sleep_ticks: 0,
            action_counts: BTreeMap::new(),
            extinct_at_tick: None,
            runtime_errors: Vec::new(),
        };
        tracker.sync_world_organisms(world, true);
        if let Some(dressing) = world.island_dressing_state() {
            let ids: BTreeSet<u64> = dressing.eggs.keys().copied().collect();
            tracker.eggs_seen.extend(ids.iter().copied());
            tracker.prev_eggs = ids;
        }
        tracker
    }

    fn resolve_generation(&mut self, parent_genome_ids: &[GenomeId], genome_id: GenomeId) -> u32 {
        if let Some(&gen) = self.genome_generations.get(&genome_id.0) {
            return gen;
        }
        let gen = if parent_genome_ids.is_empty() {
            1
        } else {
            parent_genome_ids
                .iter()
                .map(|gid| self.genome_generations.get(&gid.0).copied().unwrap_or(1))
                .max()
                .unwrap_or(1)
                + 1
        };
        self.genome_generations.insert(genome_id.0, gen);
        gen
    }

    /// Give each living founder its own reachable opportunity before the next decision.
    pub(crate) fn provision_island(
        &mut self,
        world: &mut HeadlessWorld,
        natural_supplies: bool,
    ) -> Result<(), alife_core::ScaffoldContractError> {
        let Some(supplies) = self.supplies.as_mut() else {
            return Ok(());
        };
        let objects = world.object_snapshots();
        let mut reserved = BTreeSet::new();
        for actor in objects.iter().filter(|o| o.kind == WorldObjectKind::Agent) {
            let Some(id) = actor.organism_id else {
                continue;
            };
            let Some(record) = world.organism_registry().get(id) else {
                continue;
            };
            if !record.lifecycle().is_alive() {
                continue;
            }
            let hungry = record.biochemistry().homeostasis.drives.hunger > 0.15;
            // Observe access before assisted placement, without reserving food or steering decisions.
            let reachable = |world: &HeadlessWorld, o: &WorldObject| {
                o.carried_by == Some(id)
                    || (o.carried_by.is_none()
                        && (o.position.x - actor.position.x).hypot(o.position.z - actor.position.z) <= 5.0
                        && world.route_segment_is_clear(actor.position, o.position))
            };
            if hungry {
                let life = self.individuals.entry(id.raw()).or_default();
                life.hungry_ticks += 1;
                life.hungry_ticks_with_reachable_food +=
                    u64::from(objects.iter().any(|o| is_edible_food(world, o) && reachable(world, o)));
            }
            if self.organisms.get(&id.raw()).is_none_or(|o| o.generation != 1) {
                continue;
            }
            let access = supplies.founder_access.entry(id.raw()).or_default();
            access.hungry_ticks += u64::from(hungry);
            for food in [true, false] {
                let available = objects.iter().find(|o| {
                    if o.consumed || reserved.contains(&o.id.raw()) {
                        return false;
                    }
                    let useful = if food {
                        is_edible_food(world, o)
                    } else {
                        matches!(o.kind, WorldObjectKind::Ball | WorldObjectKind::ActivityToy)
                    };
                    useful && reachable(world, o)
                });
                let supplied = if let Some(item) = available {
                    reserved.insert(item.id.raw());
                    true
                } else if natural_supplies {
                    false
                } else {
                    // Pick a reachable spot outside immediate pickup range. The animal still has to act.
                    let spot = (0..8).find_map(|i| {
                        let angle =
                            i as f32 * std::f32::consts::FRAC_PI_4 + if food { 0.0 } else { std::f32::consts::PI };
                        let x = actor.position.x + 1.5 * angle.cos();
                        let z = actor.position.z + 1.5 * angle.sin();
                        let y = world.terrain().map_or(Some(actor.position.y), |t| t.surface().height(x, z))?;
                        let pos = alife_core::Vec3f::new(x, y, z);
                        world.route_segment_is_clear(actor.position, pos).then_some(pos)
                    });
                    if let Some(position) = spot {
                        let key = (id.raw(), food);
                        let previous = self.placed_supplies.get(&key).and_then(|old| {
                            objects.iter().find(|o| {
                                o.id == *old
                                    && !o.consumed
                                    && o.carried_by.is_none()
                                    && !reserved.contains(&old.raw())
                                    && (!food || is_edible_food(world, o))
                            })
                        });
                        let item = if let Some(item) = previous {
                            world.editor_move_object(item.id, position)?;
                            item.id
                        } else if food {
                            let variety = FoodVariety::from_seed(id.raw().wrapping_add(world.tick().raw()));
                            world.spawn_player_food(position, variety)?
                        } else {
                            let label = format!("island ball {} {}", id.raw(), world.tick().raw());
                            world.spawn_toy(&label, position, true)?
                        };
                        reserved.insert(item.raw());
                        self.placed_supplies.insert(key, item);
                        if food {
                            supplies.food_replenishments += 1;
                        } else {
                            supplies.toy_replenishments += 1;
                        }
                        true
                    } else {
                        false
                    }
                };
                if food && supplied && hungry {
                    access.hungry_ticks_with_food += 1;
                }
                if !food && !supplied {
                    access.ticks_without_toy += 1;
                }
            }
        }
        Ok(())
    }

    fn sync_world_organisms(&mut self, world: &HeadlessWorld, initial: bool) {
        let mut records: Vec<_> = world.organism_registry().iter().collect();
        records.sort_unstable_by_key(|r| r.organism_id().raw());

        for record in records {
            let raw = record.organism_id().raw();
            let bio = record.biochemistry();
            let matured = reached_maturity(record, world.tick());
            let puberty = bio.development.puberty_reached;
            let life = self.individuals.entry(raw).or_default();
            life.premature_reproductive_drive |= !puberty && bio.homeostasis.drives.reproductive_drive != 0.0;

            if let Some(entry) = self.organisms.get_mut(&raw) {
                if entry.death_tick.is_some() {
                    continue;
                }
                entry.reached_puberty |= puberty;
                entry.matured_adult |= matured;
                if record.lifecycle().is_alive() {
                    entry.last_energy = bio.body.energy;
                    entry.last_health = bio.body.health;
                    entry.last_injury = bio.body.injury;
                } else {
                    let death_tick = record.lifecycle().death_tick().map(|t| t.raw()).unwrap_or(world.tick().raw());
                    entry.record_death(death_tick, bio);
                }
            } else {
                let gen = self.resolve_generation(&record.genome().parent_genome_ids, record.genome().id);
                let ref_life = PassiveBodyUpkeepPolicy::reference_lifespan_ticks(record.phenotype());
                let (death_tick, cause_of_death) = match record.lifecycle() {
                    OrganismLifecycle::Alive => (None, None),
                    OrganismLifecycle::Dead { death_tick } => {
                        let d_age = death_tick.raw().saturating_sub(record.birth_tick().raw());
                        (
                            Some(death_tick.raw()),
                            Some(classify_death_cause(
                                bio.body.energy,
                                bio.body.health,
                                bio.body.injury,
                                d_age,
                                ref_life,
                            )),
                        )
                    }
                };
                self.organisms.insert(
                    raw,
                    OrganismTelemetry {
                        generation: gen,
                        // Founders only earn survival time observed during this trial.
                        birth_tick: if initial { world.tick().raw() } else { record.birth_tick().raw() },
                        death_tick,
                        cause_of_death,
                        reached_puberty: puberty,
                        matured_adult: matured,
                        last_energy: bio.body.energy,
                        last_health: bio.body.health,
                        last_injury: bio.body.injury,
                        reference_lifespan_ticks: ref_life,
                        lineage_id: record.genome().lineage_id.0,
                        mutation_count: record.genome().provenance.mutations.len(),
                        kin_scent_mutation_count: record.genome().provenance.kin_scent_mutations().count(),
                        phenotype: record.phenotype().clone(),
                    },
                );
            }
        }
    }

    // The GPU can retire a dead resident before the world registry is sampled.
    // Its terminal biology is available only until the next tick.
    pub(crate) fn observe_retirements(
        &mut self,
        terminal: impl Fn(alife_core::OrganismId) -> Option<alife_core::BiochemistryState>,
    ) {
        for (&id, entry) in &mut self.organisms {
            if entry.death_tick.is_none() {
                if let Some(bio) = terminal(alife_core::OrganismId(id)) {
                    entry.record_death(bio.tick.raw(), &bio);
                }
            }
        }
    }

    pub(crate) fn observe_tick(&mut self, world: &HeadlessWorld, summaries: &[LiveBrainTickSummary]) {
        let organisms_before = self.organisms.len();

        let mut summary_by_org: BTreeMap<u64, &LiveBrainTickSummary> = BTreeMap::new();
        for summary in summaries {
            summary_by_org.insert(summary.organism_id.raw(), summary);
            if let Some(kind) = summary.selected_action_kind {
                *self.action_counts.entry(format!("{kind:?}")).or_insert(0) += 1;
            }
            let mut meals = 0;
            if let Some(motor) = &summary.motor_execution {
                for receipt in &motor.channel_receipts {
                    if receipt.command.primitive != HeadlessActionIds::EAT {
                        continue;
                    }
                    if receipt.phase == ActionPhase::Attempt {
                        let life = self.individuals.entry(summary.organism_id.raw()).or_default();
                        life.failed_eat_attempts += 1;
                        let reason = receipt.eat_failure.unwrap_or(EatFailureReason::Other);
                        *life.eat_failure_counts.entry(reason.as_str().to_string()).or_insert(0) += 1;
                    }
                    let acquired = receipt
                        .grip_transfers
                        .iter()
                        .filter(|transfer| transfer.kind == GripTransferKind::Acquired)
                        .count() as u64;
                    if acquired > 0 {
                        self.individuals.entry(summary.organism_id.raw()).or_default().eat_pickups += acquired;
                    }
                    if receipt.phase == ActionPhase::Completed
                        && receipt.physical.contact == alife_core::PhysicalContactKind::Consumed
                    {
                        meals += 1;
                    }
                }
            }
            if meals == 0
                && summary.selected_action_id == Some(HeadlessActionIds::EAT)
                && summary.patch_success == Some(true)
                && summary.physical_contact == Some(alife_core::PhysicalContactKind::Consumed)
            {
                meals = 1;
            }
            self.meals_eaten = self.meals_eaten.saturating_add(meals);
            self.individuals.entry(summary.organism_id.raw()).or_default().observe_meals(world.tick().raw(), meals);
            if let Some(founder) =
                self.supplies.as_mut().and_then(|s| s.founder_access.get_mut(&summary.organism_id.raw()))
            {
                founder.meals_eaten += meals;
                if meals != 0 {
                    founder.last_meal_tick = Some(world.tick().raw());
                }
            }
        }

        for record in world.organism_registry().iter() {
            if record.pregnancy().is_some_and(|p| p.conceived_at == world.tick()) {
                self.conceptions += 1;
            }
            if !record.lifecycle().is_alive() {
                continue;
            }
            if let Some(founder) =
                self.supplies.as_mut().and_then(|s| s.founder_access.get_mut(&record.organism_id().raw()))
            {
                let bio = record.biochemistry();
                let drives = &bio.homeostasis.drives;
                founder.end_energy = bio.body.energy;
                founder.peak_hunger = founder.peak_hunger.max(drives.hunger);
                founder.peak_loneliness = founder.peak_loneliness.max(drives.loneliness);
                founder.peak_reproductive_drive = founder.peak_reproductive_drive.max(drives.reproductive_drive);
                if bio.development.puberty_reached {
                    founder.puberty_tick.get_or_insert(world.tick().raw());
                    founder.adult_opportunity_ticks += u64::from(bio.reproduction.mating_opportunity >= 0.5);
                    founder.ready_ticks += u64::from(bio.reproduction.ready);
                }
            }
            let sleeping = record.sleep_phase() != SleepPhase::Awake || record.biochemistry().body.sleeping;
            if sleeping {
                let life = self.individuals.entry(record.organism_id().raw()).or_default();
                life.slept_after_meal |= life.last_meal_tick.is_some_and(|t| t < world.tick().raw());
                self.sleep_ticks = self.sleep_ticks.saturating_add(1);
                self.rest_ticks = self.rest_ticks.saturating_add(1);
            } else if let Some(summary) = summary_by_org.get(&record.organism_id().raw()) {
                let rested = summary.selected_action_kind == Some(ActionKind::Rest)
                    || summary.motor_execution.as_ref().is_some_and(|m| {
                        m.requested_channels.iter().any(|ch| ch.primitive == ActionKind::Rest.canonical_id())
                    });
                if rested {
                    self.rest_ticks = self.rest_ticks.saturating_add(1);
                }
            }
        }

        self.sync_world_organisms(world, false);

        if let Some(dressing) = world.island_dressing_state() {
            let current_eggs: BTreeSet<u64> = dressing.eggs.keys().copied().collect();
            for &egg_id in &current_eggs {
                if self.eggs_seen.insert(egg_id) {
                    self.eggs_laid = self.eggs_laid.saturating_add(1);
                }
            }
            let hatched_candidates = self.prev_eggs.iter().filter(|id| !current_eggs.contains(*id)).count() as u64;
            if hatched_candidates > 0 && self.organisms.len() > organisms_before {
                let new_borns = (self.organisms.len() - organisms_before) as u64;
                self.eggs_hatched = self.eggs_hatched.saturating_add(hatched_candidates.min(new_borns));
            }
            self.prev_eggs = current_eggs;
        }

        let alive_now = world.organism_registry().iter().filter(|r| r.lifecycle().is_alive()).count();
        let eggs_now = world.island_dressing_state().map_or(0, |d| d.eggs.len());
        if world.island_hatch_limit().is_some_and(|limit| alive_now >= usize::from(limit)) {
            self.ticks_at_hatch_limit += 1;
            let waiting = world.ready_island_egg_count();
            self.ticks_with_ready_eggs_at_limit += u64::from(waiting > 0);
            self.peak_ready_eggs_at_limit = self.peak_ready_eggs_at_limit.max(waiting);
        }
        if alive_now == 0 && eggs_now == 0 && self.extinct_at_tick.is_none() {
            self.extinct_at_tick = Some(world.tick().raw());
        }
    }

    pub(crate) fn is_extinct(&self) -> bool {
        self.extinct_at_tick.is_some()
    }

    pub(crate) fn finalize(
        &self,
        config: &GenerationalSurvivorConfig,
        loaded: &LoadedCheckpointGermline,
        world: &HeadlessWorld,
        hardware: serde_json::Value,
        ticks_executed: u64,
        elapsed_seconds: f64,
    ) -> GenerationalSurvivorReport {
        type TraitExtractor = (&'static str, fn(&CreaturePhenotype) -> f64);

        let end_tick = world.tick().raw();

        let mut by_gen_map: BTreeMap<u32, Vec<&OrganismTelemetry>> = BTreeMap::new();
        for org in self.organisms.values() {
            by_gen_map.entry(org.generation).or_default().push(org);
        }

        let mut by_generation = Vec::new();
        let mut genetic_diversity_by_generation = Vec::new();
        let mut max_generation_reached = 0u32;

        for (&gen, rows) in &by_gen_map {
            max_generation_reached = max_generation_reached.max(gen);
            let alive = rows.iter().filter(|o| o.death_tick.is_none()).count();
            let dead = rows.len() - alive;
            let reached_puberty = rows.iter().filter(|o| o.reached_puberty).count();
            let matured_adult = rows.iter().filter(|o| o.matured_adult).count();
            let lineages: BTreeSet<u64> = rows.iter().map(|o| o.lineage_id).collect();
            let total_mutations: usize = rows.iter().map(|o| o.mutation_count).sum();
            let kin_scent_mutations = Some(rows.iter().map(|o| o.kin_scent_mutation_count).sum());

            by_generation.push(PerGenerationCounts {
                generation: gen,
                born: rows.len(),
                alive_at_end: alive,
                dead_at_end: dead,
                reached_puberty,
                matured_adult,
                distinct_lineages: lineages.len(),
                total_mutations,
                kin_scent_mutations,
            });

            let mut chemistry = BTreeMap::new();
            let chem_loci: &[TraitExtractor] = &[
                ("hunger_threshold", |p| f64::from(p.chemistry.hunger_threshold)),
                ("fatigue_threshold", |p| f64::from(p.chemistry.fatigue_threshold)),
                ("sleep_threshold", |p| f64::from(p.chemistry.sleep_threshold)),
                ("reproductive_threshold", |p| f64::from(p.chemistry.reproductive_threshold)),
                ("stress_baseline", |p| f64::from(p.chemistry.stress_baseline)),
                ("reward_sensitivity", |p| f64::from(p.chemistry.reward_sensitivity)),
                ("bonding_sensitivity", |p| f64::from(p.chemistry.bonding_sensitivity)),
                ("hormone_production", |p| f64::from(p.chemistry.hormone_production)),
                ("hormone_decay", |p| f64::from(p.chemistry.hormone_decay)),
                ("brain_atp_efficiency", |p| f64::from(p.chemistry.brain_atp_efficiency)),
            ];
            for &(name, extract) in chem_loci {
                let vals: Vec<f64> = rows.iter().map(|o| extract(&o.phenotype)).collect();
                chemistry.insert(name.to_string(), mean_std(&vals));
            }

            let mut predisposition = BTreeMap::new();
            let predis_loci: &[TraitExtractor] = &[
                ("reflex_strength", |p| f64::from(p.predisposition.reflex_strength)),
                ("food_attraction", |p| f64::from(p.predisposition.food_attraction)),
                ("hazard_aversion", |p| f64::from(p.predisposition.hazard_aversion)),
                ("social_attention", |p| f64::from(p.predisposition.social_attention)),
                ("novelty_bias", |p| f64::from(p.predisposition.novelty_bias)),
            ];
            for &(name, extract) in predis_loci {
                let vals: Vec<f64> = rows.iter().map(|o| extract(&o.phenotype)).collect();
                predisposition.insert(name.to_string(), mean_std(&vals));
            }

            let mut body_and_reproduction = BTreeMap::new();
            let body_loci: &[TraitExtractor] = &[
                ("metabolic_efficiency", |p| f64::from(p.body.metabolic_efficiency)),
                ("size_scale", |p| f64::from(p.body.size_scale)),
                ("temperature_tolerance", |p| f64::from(p.body.temperature_tolerance)),
                ("lifespan_scale", |p| f64::from(p.body.lifespan_scale)),
                ("fertility", |p| f64::from(p.reproduction.fertility)),
                ("parental_investment", |p| f64::from(p.reproduction.parental_investment)),
            ];
            for &(name, extract) in body_loci {
                let vals: Vec<f64> = rows.iter().map(|o| extract(&o.phenotype)).collect();
                body_and_reproduction.insert(name.to_string(), mean_std(&vals));
            }

            genetic_diversity_by_generation.push(GenerationGeneticStats {
                generation: gen,
                organism_count: rows.len(),
                distinct_lineages: lineages.len(),
                total_mutations,
                kin_scent_mutations,
                chemistry,
                predisposition,
                body_and_reproduction,
            });
        }

        let gen1_founders = by_gen_map.get(&1).map_or(0, Vec::len);
        let gen2_rows = by_gen_map.get(&2).map(Vec::as_slice).unwrap_or(&[]);
        let gen2_born = gen2_rows.len();
        let gen2_reached_puberty = gen2_rows.iter().filter(|o| o.reached_puberty).count();
        let gen2_matured = gen2_rows.iter().filter(|o| o.matured_adult).count();
        let gen3_born = by_gen_map.get(&3).map_or(0, Vec::len);
        let alive_at_end = self.organisms.values().filter(|o| o.death_tick.is_none()).count();
        let dead_at_end = self.organisms.len() - alive_at_end;

        let mut lifespans: Vec<f64> = self
            .organisms
            .values()
            .map(|o| (o.death_tick.unwrap_or(end_tick).saturating_sub(o.birth_tick)) as f64)
            .collect();
        let mean_lifespan_ticks =
            if lifespans.is_empty() { 0.0 } else { lifespans.iter().sum::<f64>() / lifespans.len() as f64 };
        let median_lifespan_ticks = median_sorted(&mut lifespans);

        let completed: Vec<f64> = self
            .organisms
            .values()
            .filter_map(|o| o.death_tick.map(|d| d.saturating_sub(o.birth_tick) as f64))
            .collect();
        let mean_completed_lifespan_ticks =
            if completed.is_empty() { None } else { Some(completed.iter().sum::<f64>() / completed.len() as f64) };

        let mut cause_of_death = CauseOfDeathBreakdown::default();
        for org in self.organisms.values() {
            match org.cause_of_death {
                Some(DeathCause::Starvation) => cause_of_death.starvation += 1,
                Some(DeathCause::Injury) => cause_of_death.injury += 1,
                Some(DeathCause::OldAge) => cause_of_death.old_age += 1,
                Some(DeathCause::Unknown) => cause_of_death.unknown += 1,
                None => {}
            }
        }

        let living: Vec<&OrganismTelemetry> = self.organisms.values().filter(|o| o.death_tick.is_none()).collect();
        let mean_end_energy = (!living.is_empty())
            .then(|| living.iter().map(|o| f64::from(o.last_energy)).sum::<f64>() / living.len() as f64);
        let mean_end_health = (!living.is_empty())
            .then(|| living.iter().map(|o| f64::from(o.last_health)).sum::<f64>() / living.len() as f64);

        let final_edible_foods = count_edible_foods(world);
        let ecology_collapsed = final_edible_foods == 0;

        let generations = GenerationCounts {
            gen1_founders,
            gen2_born,
            gen2_reached_puberty,
            gen2_matured,
            gen3_born,
            alive_at_end,
            dead_at_end,
            max_generation_reached,
            by_generation,
        };

        let ecology = EcologySummary {
            island_supplies: self.supplies.clone(),
            initial_edible_foods: self.initial_edible_foods,
            final_edible_foods,
            resources_regrown: u64::from(world.ecology_metrics().resources_regrown),
            world_objects_at_end: world.object_count(),
            ecology_collapsed,
        };

        let (graduation_passed, criteria) =
            evaluate_graduation_criteria(&config.thresholds, &generations, &ecology, &self.runtime_errors);

        let germline_v11 = match &loaded.germline_v11 {
            Some(v11) => GermlineV11Summary {
                restored: true,
                source: loaded.germline_source.to_string(),
                dendritic_branch_count: v11.dendritic_branches.branches().len(),
                vnext_sparse_edge_count: v11.vnext_sparse_edges.len(),
                vnext_flags: v11.vnext_config.flags_u32(!v11.vnext_sparse_edges.is_empty()),
                kv_scratchpad_enabled: v11.vnext_config.kv_scratchpad_enabled,
            },
            None => GermlineV11Summary {
                restored: false,
                source: "canonical_default".to_string(),
                dendritic_branch_count: 0,
                vnext_sparse_edge_count: 0,
                vnext_flags: 0,
                kv_scratchpad_enabled: false,
            },
        };

        let mut individuals = self.individuals.clone();
        for (id, org) in &self.organisms {
            let life = individuals.entry(*id).or_default();
            life.birth_tick = org.birth_tick;
            life.death_tick = org.death_tick;
            life.starved = org.cause_of_death == Some(DeathCause::Starvation);
            life.generation = org.generation;
            life.matured = org.matured_adult;
            life.alive = org.death_tick.is_none();
        }
        GenerationalSurvivorReport {
            schema: GENERATIONAL_SURVIVOR_SCHEMA.to_string(),
            schema_version: GENERATIONAL_SURVIVOR_SCHEMA_VERSION,
            eat_interaction_protocol: Some(alife_world::EAT_INTERACTION_PROTOCOL.to_string()),
            execution_backend: config.backend.as_str().to_string(),
            hardware,
            checkpoint_path: config.checkpoint_path.display().to_string(),
            checkpoint_sha256: loaded.sha256.clone(),
            policy_version: loaded.policy_version,
            sensor_profile: format!("{:?}", loaded.sensor_profile),
            habitat: config.habitat.as_str().to_string(),
            seed: config.seed,
            founders_requested: config.founders,
            adult_founders: config.adult_founders,
            natural_supplies: config.natural_supplies,
            mutations_disabled: config.mutations_disabled,
            guided_evolution_v1: world.guided_evolution_stats(),
            gpu_learning_v1: None,
            requested_hatch_limit: config.hatch_limit,
            effective_hatch_limit: world.island_hatch_limit(),
            ticks_at_hatch_limit: self.ticks_at_hatch_limit,
            ticks_with_ready_eggs_at_limit: self.ticks_with_ready_eggs_at_limit,
            peak_ready_eggs_at_limit: self.peak_ready_eggs_at_limit,
            individuals,
            ticks_requested: config.ticks,
            ticks_executed,
            extinct_at_tick: self.extinct_at_tick,
            elapsed_seconds,
            germline_v11,
            generations,
            survival_and_physiology: SurvivalPhysiologyMetrics {
                median_lifespan_ticks,
                mean_lifespan_ticks,
                mean_completed_lifespan_ticks,
                cause_of_death,
                meals_eaten: self.meals_eaten,
                rest_ticks: self.rest_ticks,
                sleep_ticks: self.sleep_ticks,
                mating_events: self.conceptions,
                pregnancies_at_end: world.organism_registry().iter().filter(|r| r.pregnancy().is_some()).count(),
                eggs_laid: self.eggs_laid,
                eggs_hatched: self.eggs_hatched,
                eggs_incubating_at_end: world.island_dressing_state().map_or(0, |d| d.eggs.len()),
                mean_end_energy,
                mean_end_health,
                action_counts: self.action_counts.clone(),
            },
            ecology,
            genetic_diversity_by_generation,
            runtime_errors: self.runtime_errors.clone(),
            graduation_passed: graduation_passed && config.eligible_for_graduation(world),
            thresholds: config.thresholds.clone(),
            criteria,
        }
    }
}

pub fn evaluate_graduation_criteria(
    thresholds: &GraduationThresholds,
    generations: &GenerationCounts,
    ecology: &EcologySummary,
    runtime_errors: &[String],
) -> (bool, Vec<GraduationCriterionResult>) {
    let criteria = vec![
        GraduationCriterionResult {
            name: "zero_runtime_errors".to_string(),
            passed: !thresholds.require_zero_errors || runtime_errors.is_empty(),
            actual: runtime_errors.len().to_string(),
            required: if thresholds.require_zero_errors { "0".to_string() } else { "any".to_string() },
            description: "Zero crashes, fail-stops, or world/registry contract errors".to_string(),
        },
        GraduationCriterionResult {
            name: "ecology_sustained".to_string(),
            passed: !thresholds.require_ecology_sustained || !ecology.ecology_collapsed,
            actual: ecology.final_edible_foods.to_string(),
            required: if thresholds.require_ecology_sustained {
                ">= 1 edible food".to_string()
            } else {
                "any".to_string()
            },
            description: "Habitat food ecology must remain active without resource collapse".to_string(),
        },
        GraduationCriterionResult {
            name: "alive_at_end".to_string(),
            passed: generations.alive_at_end >= thresholds.min_alive_at_end,
            actual: generations.alive_at_end.to_string(),
            required: format!(">= {}", thresholds.min_alive_at_end),
            description: "Sustainable living cohort remaining at horizon end".to_string(),
        },
        GraduationCriterionResult {
            name: "gen2_born".to_string(),
            passed: generations.gen2_born >= thresholds.min_gen2_born,
            actual: generations.gen2_born.to_string(),
            required: format!(">= {}", thresholds.min_gen2_born),
            description: "Founders produced real diploid Gen 2 offspring".to_string(),
        },
        GraduationCriterionResult {
            name: "gen2_matured".to_string(),
            passed: generations.gen2_matured >= thresholds.min_gen2_matured,
            actual: generations.gen2_matured.to_string(),
            required: format!(">= {}", thresholds.min_gen2_matured),
            description: "Gen 2 offspring survived and matured into adulthood".to_string(),
        },
        GraduationCriterionResult {
            name: "gen3_born".to_string(),
            passed: generations.gen3_born >= thresholds.min_gen3_born,
            actual: generations.gen3_born.to_string(),
            required: format!(">= {}", thresholds.min_gen3_born),
            description: "Gen 2 cohort produced real Gen 3 offspring".to_string(),
        },
        GraduationCriterionResult {
            name: "max_generation_reached".to_string(),
            passed: generations.max_generation_reached >= thresholds.min_max_generation_reached,
            actual: generations.max_generation_reached.to_string(),
            required: format!(">= {}", thresholds.min_max_generation_reached),
            description: "Highest biological generation reached during the run".to_string(),
        },
    ];
    let passed = criteria.iter().all(|c| c.passed);
    (passed, criteria)
}

pub(crate) fn load_checkpoint_germline(path: &Path) -> Result<LoadedCheckpointGermline, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let sha256 = alife_training::native_receipt::sha256(&bytes);
    let checkpoint = CurrentTrainingCheckpointV1::decode(&bytes)?;
    let policy_version = checkpoint.handoff.policy_version;
    let foundation = checkpoint
        .handoff
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or("checkpoint handoff does not contain an N2048 foundation candidate asset")?;
    let sensor_profile = foundation.manifest().sensor_profile();
    #[cfg(feature = "cpu-training")]
    let actor_config = checkpoint.handoff.actor.config;

    let mut donor = None;
    let mut germline_source = "checkpoint_live_structural_topology";
    let inherited = checkpoint.handoff.compiler_inputs.genome().inherited_wiring.as_deref();
    let germline_v11 = if let Some(life) = &checkpoint.life {
        let save = PortableSaveFile::from_json_str(&life.world_json)?;
        let creature = save.creatures.first();
        donor = creature.and_then(|c| {
            save.world
                .organism_records
                .as_deref()?
                .iter()
                .find(|r| {
                    r.organism_id() == c.organism_id
                        && &r.phenotype().brain_genome == checkpoint.handoff.compiler_inputs.genome()
                })
                .map(|r| r.genome().clone())
        });
        let maybe_ref = creature.and_then(|c| c.gpu_brain.as_ref()).and_then(|g| g.live_structural_topology.as_ref());
        if let Some(wiring) = inherited {
            // An already expressed descendant has a fresh birth template.
            // Never inherit its subsequent edits or add its relays twice.
            germline_source = "inherited_neural_wiring";
            Some(wiring.clone())
        } else if donor.as_ref().is_some_and(|d| d.brain.construction.n2048_germline_branches.is_some())
            || !checkpoint.handoff.compiler_inputs.genome().neural_allocation.is_default()
        {
            // A modern procedural template is intentionally empty. Rebuild
            // the inherited circuits once, excluding later structural edits.
            None
        } else if let Some(asset_ref) = maybe_ref {
            let entry = save
                .assets
                .entries
                .iter()
                .find(|entry| entry.asset_id == asset_ref.asset_id)
                .ok_or("checkpoint live_structural_topology asset missing from save manifest")?;
            if entry.digest != asset_ref.digest {
                return Err("checkpoint live_structural_topology digest mismatch".into());
            }
            let topology_bytes = life.asset_bytes(&entry.relative_path)?;
            let topology: GpuLiveTopologyCheckpointV1 = serde_json::from_slice(&topology_bytes)?;
            Some(InheritedNeuralWiring {
                dendritic_branches: topology.v11_checkpoint.dendritic_branches,
                vnext_config: topology.v11_checkpoint.vnext_config,
                vnext_sparse_edges: topology.v11_checkpoint.vnext_sparse_edges,
            })
        } else {
            None
        }
    } else {
        germline_source = "inherited_neural_wiring";
        inherited.cloned()
    };

    Ok(LoadedCheckpointGermline {
        donor,
        germline_source,
        sha256,
        policy_version,
        compiler_inputs: checkpoint.handoff.compiler_inputs,
        sensor_profile,
        germline_v11,
        #[cfg(feature = "cpu-training")]
        actor_config,
    })
}

pub(crate) fn build_cohort_world(
    config: &GenerationalSurvivorConfig,
    loaded: &LoadedCheckpointGermline,
) -> Result<CanonicalNewGame, Box<dyn std::error::Error>> {
    if config.founders < 2 || config.founders > 8 {
        return Err(format!("founders must be in 2..=8 for canonical cohort admission, got {}", config.founders).into());
    }
    let mut world_config = CanonicalNewGameConfig::phase3(config.seed, config.founders)?;
    world_config.brain_class = BrainScaleTier::Standard2048;
    world_config.sensor_profile = loaded.sensor_profile;
    let mut game = create_canonical_new_game_with_n2048_germline(
        &world_config,
        &loaded.compiler_inputs,
        loaded.donor.as_ref(),
        loaded.germline_v11.as_ref(),
    )?;
    if config.habitat == GenerationalHabitat::Island {
        game.world.enable_island_v2_for_new_game()?;
        if let Some(limit) = config.hatch_limit {
            game.world.set_island_hatch_limit(limit);
        }
        if config.mutations_disabled {
            game.world.disable_island_offspring_mutations()?;
        }
    } else if config.mutations_disabled {
        return Err("--no-mutations requires the Island habitat".into());
    }
    if config.guided_evolution {
        game.world.enable_guided_evolution_for_new_game()?;
    }
    if config.adult_founders {
        game.world.start_with_adult_founders()?;
    }
    game.world.validate_organism_bindings()?;
    Ok(game)
}

fn ask_before_exit(directory: &Path, request: u64, status: &str, can_wait: bool) -> std::io::Result<bool> {
    let answer = directory.join(format!("{request}.reply"));
    let choices = if can_wait { "wait or stop" } else { "stop after inspection" };
    let prompt = format!("{status}\nWrite {choices} to {}", answer.display());
    fs::write(directory.join(format!("{request}.request")), &prompt)?;
    eprintln!("{prompt}");
    loop {
        match fs::read_to_string(&answer) {
            Ok(text) if can_wait && text.trim() == "wait" => return Ok(true),
            Ok(text) if text.trim() == "stop" => return Ok(false),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn run_gpu_cohort(
    config: &GenerationalSurvivorConfig,
    loaded: &LoadedCheckpointGermline,
    game: CanonicalNewGame,
) -> Result<GenerationalSurvivorReport, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let archive_dir = alife_storage::TemporaryDirectory::new()?;
    let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
        backend,
        game.world,
        config.seed,
        BrainScaleTier::Standard2048,
        loaded.sensor_profile,
        alife_archive::LineageLibraryConfig::profile_default(archive_dir.path()),
        format!("generational-cohort-{}", config.seed),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    if std::env::var_os("ALIFE_SLM_PRIOR_BACKEND").is_none() {
        runtime.disable_semantic_prior();
    }
    let hardware = serde_json::to_value(runtime.live_hardware_receipt())?;

    // Sleep transitions need a journal publisher even in a disposable evaluation.
    // Bind the exact founder brains after their inherited topology is installed.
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
        format!("generational-cohort-{}", config.seed),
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
    let mut learning = config.observe_learning.then(GpuLearningEvidence::default);
    let mut ticks_executed = 0u64;
    let mut requests = 0;
    let mut stop_requested = false;
    if let Some(directory) = &config.stall_control {
        fs::create_dir(directory)?;
    }

    for _ in 0..config.ticks {
        tracker.provision_island(runtime.world_mut(), config.natural_supplies)?;
        // Publishing a checkpoint can pause a tick. Count supplies and hunger only once.
        let timeout = Duration::from_secs(60);
        let mut deadline = Instant::now() + timeout;
        let outcome = loop {
            match runtime.survivor_tick_outcome() {
                pending @ Ok(GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending)) => {
                    if Instant::now() >= deadline {
                        let Some(directory) = &config.stall_control else {
                            break pending;
                        };
                        requests += 1;
                        if !ask_before_exit(
                            directory,
                            requests,
                            &format!(
                                "Checkpoint still pending at tick {ticks_executed}. {}",
                                runtime.persistence_shutdown_diagnostics()
                            ),
                            true,
                        )? {
                            stop_requested = true;
                            break pending;
                        }
                        deadline = Instant::now() + timeout;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                result => break result,
            }
        };
        match outcome {
            Ok(GpuLiveTickOutcome::Progressed(summaries)) => {
                ticks_executed += 1;
                if let Some(evidence) = &mut learning {
                    evidence.observe(&runtime);
                }
                tracker.observe_tick(runtime.live_world(), &summaries);
                tracker.observe_retirements(|id| runtime.foundation_terminal_biology(id));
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

        // Newborn wiring is installed by normal admission before the
        // first dispatch, exactly as in an unevaluated game.
        if tracker.is_extinct() || !tracker.runtime_errors.is_empty() {
            break;
        }
    }

    if let Err(error) = runtime.live_world().validate_organism_bindings() {
        tracker.runtime_errors.push(format!("final organism binding validation failed: {error}"));
    }

    // An errored GPU tick may already have committed part of its work. Keep
    // the transient archive available for inspection, but never replay the tick.
    if let (Some(directory), Some(error)) = (&config.stall_control, tracker.runtime_errors.first()) {
        if !stop_requested {
            ask_before_exit(
                directory,
                requests + 1,
                &format!(
                    "Trial failed after {ticks_executed} ticks. {error}\nTemporary archive {}\n{}",
                    archive_dir.path().display(),
                    runtime.persistence_shutdown_diagnostics()
                ),
                false,
            )?;
        }
    }

    let mut report = tracker.finalize(
        config,
        loaded,
        runtime.live_world(),
        hardware,
        ticks_executed,
        started.elapsed().as_secs_f64(),
    );
    report.gpu_learning_v1 = learning;
    Ok(report)
}

#[cfg(feature = "cpu-training")]
fn run_cpu_cohort(
    config: &GenerationalSurvivorConfig,
    loaded: &LoadedCheckpointGermline,
    mut game: CanonicalNewGame,
) -> Result<GenerationalSurvivorReport, Box<dyn std::error::Error>> {
    use alife_core::{
        cognitive_work::CognitiveWorkCounters, factorized_motor_bundle_for_candidates_with_speech_flags,
        predictive::GroundedSuccessorPredictor, sleep::SleepController, speech_prompt_flags_for_frame, BrainPhenotype,
        BrainTickStatus, Confidence, DecisionSnapshot, ExperiencePatch, ExperienceSequenceId, HysteresisState,
        JointActionSelectionV1, JointMotorCondition, LanguageGroundingLedger, MeasuredPhysiologyTransition,
        MemoryBankConfig, MemorySidecarState, NeuralActionSelection, NeuralReceptorEffects, NeuralReceptorFrame,
        NeuralReceptorPhenotype, NormalizedScalar, OrganismId, PhenotypeCompiler, PostActionOutcome, PreActionSnapshot,
        PredictionTargetReceipt, ScaffoldContractError, SensorProfileIdentity, SensoryAbiVersion, SignedValence,
        SleepPhase, Tick, TopologicalMapConfig, TopologySidecar,
    };
    use alife_runtime::canonical_preparation::{
        apply_prediction_evidence, attention_selection_policy_for, bound_alias_evidence,
        foundation_construction_development, grounded_semantic_state_from_frame, grounded_successor_state,
        predictor_for_phenotype, prepare_canonical_frame, sleep_consolidation_config_for, CanonicalPreparationInput,
    };
    use alife_training::{
        cpu::{
            apply_vnext_semantic_role_summary_cpu, decode_cpu_speech, encode_cpu_frame, omit_silent_ancillary_vocal,
            sample_cpu_joint_action, CpuDecisionBinding, CpuFoundationTrainer, CpuHardwareReceipt, CpuOrganismState,
            CpuReplayEvent, CpuSleepCycle,
        },
        StageTrainableMask, TrainingInitialState, VNextReplayContext,
    };

    struct CpuResident {
        phenotype: BrainPhenotype,
        receptors_phenotype: NeuralReceptorPhenotype,
        trainer: CpuFoundationTrainer,
        neural: CpuOrganismState,
        vnext: VNextReplayContext,
        memory: MemorySidecarState,
        topology: TopologySidecar,
        sleep: SleepController,
        replay: Vec<CpuReplayEvent>,
        structural: alife_gpu_backend::GpuV11CausalState,
        hysteresis: HysteresisState,
        next_sequence: u64,
        predictor: GroundedSuccessorPredictor,
        language_grounding: LanguageGroundingLedger,
    }

    let admit_cpu_resident = |record: &alife_world::WorldOrganismRecord,
                              world_tick: Tick|
     -> Result<CpuResident, Box<dyn std::error::Error>> {
        let organism_id = record.organism_id();
        let genome = record.genome();
        let asset = genome
            .n2048_foundation_candidate
            .as_ref()
            .or_else(|| loaded.compiler_inputs.n2048_candidate_asset())
            .ok_or("missing inherited N2048 candidate")?
            .clone();
        if asset.manifest().sensor_profile() != loaded.sensor_profile {
            return Err("inherited CPU candidate and checkpoint use different sensor profiles".into());
        }
        let capacity = alife_core::BrainCapacityClass::n2048();
        let development = record.phenotype().development_state_at(record.age_at(world_tick)?)?;
        let construction =
            foundation_construction_development(&record.phenotype().brain_genome, &capacity, &development)?;
        let (phenotype, _) = if asset.is_n2048_experimental_graph() {
            PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
                record.phenotype().brain_genome.clone(),
                construction,
                asset.clone(),
            )?
        } else {
            PhenotypeCompiler::compile_n2048_foundation_candidate(
                record.phenotype().brain_genome.clone(),
                construction,
                asset.clone(),
            )?
        };
        let receptors_phenotype = NeuralReceptorPhenotype::compile(&phenotype)?;
        let mask = StageTrainableMask::recurrent_only(&phenotype)?;
        let trainer = CpuFoundationTrainer::new(phenotype.clone(), asset, mask, loaded.actor_config)
            .map_err(|error| format!("CPU founder weights for {organism_id:?}: {error}"))?;
        let n = phenotype.neuron_count() as usize;
        let structural = alife_gpu_backend::GpuV11CausalState::for_phenotype(&phenotype)?;
        let dendrites = structural.dendritic_branches().clone();
        let vnext = VNextReplayContext::from_causal_state(&structural);
        let neural = CpuOrganismState::new(
            &phenotype,
            organism_id,
            TrainingInitialState {
                activations: vec![0.0; n],
                activity_ema: vec![0.0; n],
                metabolic_load: vec![0.0; n],
                dendrites,
            },
        )?;
        let profile_id = SensorProfileIdentity {
            profile_id: phenotype.sensor_profile().into(),
            profile_schema_version: 1,
            sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
        };
        let memory =
            MemorySidecarState::new_profiled(organism_id, profile_id, MemoryBankConfig::for_newborn(&phenotype)?)?;
        let topology = TopologySidecar::new_profiled(organism_id, profile_id, TopologicalMapConfig::default())?;
        let sleep = SleepController::new(sleep_consolidation_config_for(&phenotype)?)?;
        let predictor = predictor_for_phenotype(&phenotype)?;
        let policy = attention_selection_policy_for(&phenotype);
        Ok(CpuResident {
            structural,
            phenotype,
            receptors_phenotype,
            trainer,
            neural,
            vnext,
            memory,
            topology,
            sleep,
            replay: Vec::new(),
            hysteresis: HysteresisState {
                previous_identity: None,
                retained_ticks: 0,
                switch_margin: policy.hysteresis_margin,
            },
            next_sequence: 1,
            predictor,
            language_grounding: LanguageGroundingLedger::default(),
        })
    };

    let started = Instant::now();
    let hardware = serde_json::to_value(CpuHardwareReceipt {
        backend: "cpu-explicit-opt-in",
        architecture: std::env::consts::ARCH,
        logical_parallelism: std::thread::available_parallelism().map_or(1, usize::from),
    })?;

    let mut residents: BTreeMap<u64, CpuResident> = BTreeMap::new();
    let initial_tick = game.world.tick();
    for record in game.world.organism_registry().iter().filter(|r| r.lifecycle().is_alive()) {
        residents.insert(
            record.organism_id().raw(),
            admit_cpu_resident(record, initial_tick).map_err(|error| format!("CPU founder admission: {error}"))?,
        );
    }

    let mut tracker = CohortTracker::new(&game.world);
    let mut ticks_executed = 0u64;
    let sampling_seed = (config.seed as u32) | 1;
    let mut sampling_counter = 0u32;

    for _ in 0..config.ticks {
        tracker.provision_island(&mut game.world, config.natural_supplies)?;
        let alive_ids: Vec<OrganismId> = game
            .world
            .organism_registry()
            .iter()
            .filter(|r| r.lifecycle().is_alive())
            .map(|r| r.organism_id())
            .collect();
        let alive_set: BTreeSet<u64> = alive_ids.iter().map(|id| id.raw()).collect();
        residents.retain(|raw, _| alive_set.contains(raw));
        let admit_tick = game.world.tick();
        for &id in &alive_ids {
            if let std::collections::btree_map::Entry::Vacant(slot) = residents.entry(id.raw()) {
                let record =
                    game.world.organism_registry().get(id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                slot.insert(
                    admit_cpu_resident(record, admit_tick)
                        .map_err(|error| format!("CPU offspring admission: {error}"))?,
                );
            }
        }

        let tick_before = game.world.tick();
        let tick_after = Tick::new(tick_before.raw() + 1);
        let mut summaries = Vec::with_capacity(alive_ids.len());
        let mut body_events = BTreeMap::new();

        for &organism_id in &alive_ids {
            let mut record = game
                .world
                .organism_registry()
                .get(organism_id)
                .cloned()
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let entity_id = record.world_entity_id();
            let resident =
                residents.get_mut(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let bio = *record.biochemistry();
            let previous_phase = resident.sleep.state().phase;
            CpuSleepCycle {
                controller: &mut resident.sleep,
                neural: &mut resident.neural,
                memory: &mut resident.memory,
                predictor: &mut resident.predictor,
                topology: &mut resident.topology,
                replay: &mut resident.replay,
                v11: &mut resident.structural,
            }
            .advance(&resident.trainer, &mut record, tick_before, previous_phase)?;
            let current_phase = resident.sleep.state().phase;
            if previous_phase != SleepPhase::Awake {
                body_events.insert(
                    organism_id.raw(),
                    alife_core::BodyEventDelta { sleep_recovery: 1.0, ..alife_core::BodyEventDelta::zero() },
                );
            }
            if previous_phase != SleepPhase::Awake || current_phase != SleepPhase::Awake {
                game.world.replace_organism_record_exact(record)?;
                summaries.push(LiveBrainTickSummary {
                    schema: crate::G03_LIVE_BRAIN_LOOP_SCHEMA,
                    schema_version: crate::G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
                    organism_id,
                    tick_before,
                    tick_after,
                    world_tick_before: tick_before,
                    world_tick_after: tick_after,
                    status: BrainTickStatus::SafeIdle,
                    selected_action_kind: Some(ActionKind::Rest),
                    selected_action_id: Some(ActionKind::Rest.canonical_id()),
                    target_entity: None,
                    patch_sealed: false,
                    patch_sequence_id: None,
                    patch_success: None,
                    physical_contact: None,
                    action_failure: None,
                    motor_execution: None,
                    sealed_patch_count: 0,
                    packed_record_count: 0,
                    memory_updates: 0,
                    topology_updates: 0,
                    learning_updates: 0,
                    invalid_or_rejected_action_count: 0,
                    last_diagnostic: None,
                    causal_stages: Vec::new(),
                });
                continue;
            }

            let (draft, candidate_binding) = game.world.perception_frame_draft_with_bindings(
                organism_id,
                tick_before,
                resident.phenotype.sensor_profile(),
                bio.homeostasis,
            )?;
            let receptor_frame: NeuralReceptorFrame = bio.neural_receptor_frame(record.phenotype())?;
            let effects = NeuralReceptorEffects::from_frame(&receptor_frame, &resident.receptors_phenotype)?;
            let seq_id = ExperienceSequenceId(resident.next_sequence);
            resident.next_sequence += 1;
            let preparation = prepare_canonical_frame(
                &CanonicalPreparationInput {
                    lookahead_enabled: false,
                    alias_evidence: bound_alias_evidence(&draft, &resident.language_grounding),
                    draft,
                    candidate_binding,
                    sequence_id: seq_id,
                    homeostasis: bio.homeostasis,
                    hysteresis: resident.hysteresis,
                    policy: attention_selection_policy_for(&resident.phenotype),
                    context_limits: alife_runtime::canonical_preparation::ActiveContextLimits::for_brain(
                        &resident.phenotype,
                    ),
                    neural_receptors: receptor_frame.clone(),
                    receptor_effects: effects,
                },
                &resident.memory,
                &resident.topology,
                &resident.predictor,
                false,
            );
            if let Some(h) = preparation.hysteresis {
                resident.hysteresis = h;
            }
            let prepared = preparation.result?;
            let frame = prepared.frame;
            let finalized_recall = prepared.memory_recall;

            let enabled_routes = vec![true; resident.phenotype.projections().len()];
            let mut replay_tick = encode_cpu_frame(
                &resident.phenotype,
                &frame,
                &finalized_recall,
                &effects,
                enabled_routes,
                alife_training::cpu::cpu_structural_synapses(&resident.phenotype, &resident.structural).collect(),
            )?;
            if let Some(steps) = resident.vnext.config.requested_ponder_microsteps(&frame) {
                replay_tick.microstep_count = replay_tick.microstep_count.max(u32::from(steps));
            }
            apply_vnext_semantic_role_summary_cpu(
                &mut replay_tick.encoded_inputs,
                &frame,
                &effects,
                &resident.vnext.config,
            );
            let output = resident.neural.advance_with_vnext(
                &resident.trainer,
                replay_tick,
                &effects,
                Some(&mut resident.vnext),
            )?;
            sampling_counter = sampling_counter.wrapping_add(1);
            let mut action = sample_cpu_joint_action(
                &resident.phenotype,
                &frame,
                &output.candidate_logits,
                sampling_seed,
                sampling_counter,
                0.05,
            )?;
            let candidate = &frame.candidates()[usize::from(action.representative)];
            let confidence = Confidence::new((candidate.sensor_confidence.raw() * 65535.0).round() / 65535.0)?;
            let selected_command = candidate.to_command(organism_id, confidence)?;
            let offsets = resident.neural.effective_offsets(&resident.phenotype)?;
            let speech_payload = if action.motor_candidates[3].is_some() {
                decode_cpu_speech(&resident.trainer, &resident.neural.neural_state().activations, &offsets)?
            } else {
                None
            };
            omit_silent_ancillary_vocal(&mut action, speech_payload.as_ref())?;
            let slots: [u16; 6] = action.motor_candidates.map(|c| c.map_or(0, |i| i + 1));
            let channels = resident.phenotype.candidate_decoder().factorized_motor_channels(&resident.phenotype)?;
            let speech_flags = speech_prompt_flags_for_frame(organism_id, &frame);
            let bundle = factorized_motor_bundle_for_candidates_with_speech_flags(
                organism_id,
                seq_id,
                tick_before,
                &frame,
                slots,
                &channels,
                &selected_command,
                action.representative,
                speech_payload.as_ref(),
                speech_flags,
            )?;
            let joint_selection = JointActionSelectionV1::new(slots, &bundle)?;
            let age_before = record.age_at(tick_before)?;
            let dev_before = record.phenotype().development_state_at(age_before)?;
            let pre = PreActionSnapshot::from_cpu_neural_frame(
                seq_id,
                resident.phenotype.brain_class_id(),
                resident.phenotype.phenotype_hash(),
                record.phenotype().brain_genome.id,
                record.phenotype().brain_genome.schema_version,
                dev_before.clone(),
                frame.clone(),
            )?;
            let decision = DecisionSnapshot::from_cpu_neural_selection(
                seq_id,
                resident.phenotype.phenotype_hash(),
                output.dispatch_generation,
                output.active_activation_side,
                &frame,
                NeuralActionSelection {
                    candidate_index: action.representative,
                    logit: output.candidate_logits[usize::from(action.representative)],
                    confidence,
                    active_tiles: 1,
                    active_synapses: resident.phenotype.synapses().len() as u32,
                },
                selected_command,
            )?
            .with_finalized_memory_recall(&frame, &finalized_recall, action.representative)?;

            let binding = CpuDecisionBinding {
                sequence_id: seq_id,
                frame_digest: frame.frame_digest(),
                action_id: selected_command.action_id,
                candidate_feature_digest: candidate.feature_digest()?,
                dispatch_generation: output.dispatch_generation,
                active_activation_side: output.active_activation_side,
                joint_selection,
            };
            resident.neural.stage_selection(&resident.phenotype, &action, binding, speech_payload.is_some())?;

            let pre_context =
                finalized_recall.cognitive_context().cloned().ok_or(ScaffoldContractError::MissingPhaseData)?;
            let source_state = grounded_semantic_state_from_frame(&frame, &resident.predictor)?;
            let motor_condition = JointMotorCondition::from_bundle(&bundle)?;
            let mut forecast = resident.predictor.predict(&source_state, &motor_condition)?;
            forecast.source_digest = frame.frame_digest().0;

            let motor_receipt = game
                .world
                .apply_registered_motor_bundle(&bundle, entity_id)
                .map_err(|err| format!("CPU motor bundle failed: {err:?}"))?;
            let successor = grounded_successor_state(
                &game.world,
                entity_id,
                &motor_receipt.biology_after,
                resident.phenotype.sensor_profile(),
                &resident.predictor,
            )?;
            let target_receipt = PredictionTargetReceipt::for_successor(
                organism_id,
                seq_id,
                candidate.action_id,
                tick_before,
                frame.frame_digest().0,
                source_state,
                motor_condition,
                successor,
            )?;
            let prediction = resident.predictor.observe_frozen(&target_receipt, &forecast)?;
            let mut post_context = pre_context.clone();
            let pred_err = apply_prediction_evidence(
                &mut post_context,
                &target_receipt,
                &prediction.error,
                prediction.prediction.category_coverage,
            )?;
            let physiology =
                MeasuredPhysiologyTransition::new(motor_receipt.biology_before, motor_receipt.biology_after)?;
            let work = CognitiveWorkCounters::new(
                u64::from(resident.phenotype.neuron_count()),
                resident.phenotype.synapses().len() as u64,
                0,
                pre_context.attention.budget_receipt.work_units,
                0,
                pre_context.concept.active_concepts.len() as u64,
                pre_context.gap.active_gaps.len() as u64,
                prediction.error.len() as u64,
                0,
                0,
                1,
                0,
            )?
            .into_receipt()?;
            let succeeded = alife_core::experience::representative_joint_succeeded(
                &decision.selected_action,
                &motor_receipt.joint,
                motor_receipt.succeeded,
            );
            let mut outcome = PostActionOutcome::new(
                organism_id,
                seq_id,
                motor_receipt.outcome_tick,
                succeeded,
                motor_receipt.joint.execution,
                physiology.homeostatic_delta,
                SignedValence::ZERO,
                NormalizedScalar::new(if succeeded { 0.0 } else { 1.0 })?,
                NormalizedScalar::new(physiology.aversive_harm())?,
                physiology.energy_delta,
                NormalizedScalar::new(pred_err)?,
            )?
            .with_measured_physiology(physiology)?;
            outcome.contradiction_observed = !succeeded;
            outcome = outcome.with_v12_joint(motor_receipt.joint.clone(), work)?;
            let patch = ExperiencePatch::new_v12_with_decision(
                pre,
                decision,
                bundle.clone(),
                outcome,
                target_receipt,
                work,
                pre_context,
            )?;
            resident
                .neural
                .apply_credit(
                    &resident.trainer,
                    &patch,
                    &receptor_frame,
                    &dev_before,
                    record.phenotype().brain_genome.plasticity_parameters(),
                )
                .map_err(|error| format!("CPU outcome at tick {tick_before:?}: {error}"))?;
            let credit = alife_core::OutcomeCreditPacket::from_sealed_patch(&patch)?
                .with_biochemical_receptors(&receptor_frame)?;
            CpuReplayEvent::record(
                &mut resident.replay,
                &resident.phenotype,
                &resident.neural.checkpoint()?,
                &patch,
                &credit,
            )?;
            let _ = resident.language_grounding.observe_sealed(&patch);
            let _ = resident.memory.observe_sealed_patch(&patch);
            let _ = resident.topology.observe_sealed_patch(&patch);

            summaries.push(LiveBrainTickSummary {
                schema: crate::G03_LIVE_BRAIN_LOOP_SCHEMA,
                schema_version: crate::G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
                organism_id,
                tick_before,
                tick_after,
                world_tick_before: tick_before,
                world_tick_after: tick_after,
                status: BrainTickStatus::Normal,
                selected_action_kind: Some(selected_command.kind),
                selected_action_id: Some(selected_command.action_id),
                target_entity: selected_command.target_entity,
                patch_sealed: true,
                patch_sequence_id: Some(seq_id.0),
                patch_success: Some(motor_receipt.succeeded),
                physical_contact: Some(motor_receipt.joint.execution.contact),
                action_failure: None,
                motor_execution: Some(crate::LiveMotorExecutionTrace {
                    requested_channels: bundle.channels.clone(),
                    channel_receipts: motor_receipt.channel_receipts.clone(),
                }),
                sealed_patch_count: 1,
                packed_record_count: 0,
                memory_updates: 1,
                topology_updates: 1,
                learning_updates: 1,
                invalid_or_rejected_action_count: u32::from(!motor_receipt.succeeded),
                last_diagnostic: None,
                causal_stages: Vec::new(),
            });
        }

        if let Err(error) = game.world.try_advance_tick_with_body_events(&body_events) {
            tracker.runtime_errors.push(format!("CPU world advance failed at tick {ticks_executed}: {error}"));
            break;
        }
        ticks_executed += 1;
        tracker.observe_tick(&game.world, &summaries);
        if tracker.is_extinct() {
            break;
        }
    }

    if let Err(error) = game.world.validate_organism_bindings() {
        tracker.runtime_errors.push(format!("final organism binding validation failed: {error}"));
    }

    Ok(tracker.finalize(config, loaded, &game.world, hardware, ticks_executed, started.elapsed().as_secs_f64()))
}

/// Runs the Multi-Creature Generational Survivor Loop graduation benchmark against
/// a real saved `N2048` `.alife-checkpoint`.
pub fn run_generational_survivor_eval(
    config: &GenerationalSurvivorConfig,
) -> Result<GenerationalSurvivorReport, Box<dyn std::error::Error>> {
    config.validate_hatch_limit()?;
    if config.observe_learning && config.backend != ExecutionBackendMode::GpuAuthoritative {
        return Err("--observe-learning requires GPU authority".into());
    }
    let loaded = load_checkpoint_germline(&config.checkpoint_path)?;
    let game = build_cohort_world(config, &loaded)?;

    match config.backend {
        ExecutionBackendMode::GpuAuthoritative => run_gpu_cohort(config, &loaded, game),
        ExecutionBackendMode::CpuOptIn => {
            #[cfg(feature = "cpu-training")]
            {
                run_cpu_cohort(config, &loaded, game)
            }
            #[cfg(not(feature = "cpu-training"))]
            {
                let _ = game;
                Err("opt-in --cpu mode requires building alife_game_app with --features cpu-training".into())
            }
        }
    }
}

#[cfg(test)]
mod expression;

#[cfg(all(test, feature = "hot-weight-workbench", feature = "world-epoch"))]
mod public_approach;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hatch_limits_are_explicit_and_island_only() {
        let mut config = GenerationalSurvivorConfig::new(PathBuf::new());
        assert_eq!(config.hatch_limit, None);
        for limit in [0, alife_world::DEFAULT_ISLAND_HATCH_LIMIT, alife_world::MAX_ISLAND_HATCH_LIMIT] {
            config.hatch_limit = Some(limit);
            config.validate_hatch_limit().unwrap();
        }
        config.hatch_limit = Some(alife_world::MAX_ISLAND_HATCH_LIMIT + 1);
        assert!(config.validate_hatch_limit().is_err());
        config.hatch_limit = Some(0);
        config.habitat = GenerationalHabitat::Gardens;
        assert!(config.validate_hatch_limit().is_err());
    }

    #[test]
    fn each_interruption_needs_its_own_supervisor_reply() {
        let dir = alife_storage::TemporaryDirectory::new().unwrap();
        for (request, can_wait, reply, retry) in
            [(1, true, "wait\n", true), (2, true, "stop\n", false), (3, false, "stop", false)]
        {
            fs::write(dir.path().join(format!("{request}.reply")), reply).unwrap();
            assert_eq!(ask_before_exit(dir.path(), request, "interrupted", can_wait).unwrap(), retry);
            let prompt = fs::read_to_string(dir.path().join(format!("{request}.request"))).unwrap();
            assert_eq!(prompt.contains("wait or stop"), can_wait);
        }
    }

    #[test]
    fn r86_kin_scent_counts_match_the_inherited_alleles_in_both_generation_reports() {
        use alife_core::{CreatureGenome, OrganismId, Tick, Vec3f};
        use alife_world::{
            create_canonical_new_game_with_n2048_germline_and_breeds, FoundingBreedPlan, HabitatId, WorldOrganismRecord,
        };

        let certified = crate::certified_n2048_germline().unwrap();
        let mut cfg = CanonicalNewGameConfig::phase3(21419, 4).unwrap();
        cfg.brain_class = BrainScaleTier::Standard2048;
        cfg.sensor_profile = certified.compiler_inputs.n2048_candidate_asset().unwrap().manifest().sensor_profile();
        let founders = create_canonical_new_game_with_n2048_germline_and_breeds(
            &cfg,
            &certified.compiler_inputs,
            Some(&certified.donor_genome),
            Some(&certified.inherited_wiring),
            FoundingBreedPlan::RivalLineages,
            false,
        )
        .unwrap()
        .world;
        let mother = founders.organism_registry().get(OrganismId(1)).unwrap().genome();
        let father = founders.organism_registry().get(OrganismId(3)).unwrap().genome();
        let maternal = mother.kin_scent.unwrap().maternal;
        let paternal = father.kin_scent.unwrap().paternal;
        assert_eq!(maternal, mother.kin_scent.unwrap().paternal);
        assert_eq!(paternal, father.kin_scent.unwrap().maternal);
        let loaded = LoadedCheckpointGermline {
            sha256: crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256.to_owned(),
            policy_version: 0,
            compiler_inputs: certified.compiler_inputs.clone(),
            sensor_profile: cfg.sensor_profile,
            germline_v11: Some(certified.inherited_wiring.clone()),
            germline_source: "test_fixture",
            donor: Some(certified.donor_genome.clone()),
            #[cfg(feature = "cpu-training")]
            actor_config: Default::default(),
        };
        let mut config = GenerationalSurvivorConfig::new(PathBuf::new());
        config.seed = cfg.world_seed;
        config.habitat = GenerationalHabitat::Gardens;
        // Replay the 128 conception seeds as small registry fixtures. No brain dispatch or trial.
        let (mut affected, mut scent_changes, mut all_changes) = (0, 0, 0);
        for start in (1..=128).step_by(16) {
            let mut world = founders.clone();
            let mut tracker = CohortTracker::new(&world);
            let mut habitats = world.habitat_authority().clone();
            let mut changed = 0;
            for seed in start..start + 16 {
                let child = CreatureGenome::reproduce(mother, father, seed).unwrap();
                let loci = child.kin_scent.unwrap();
                let changes = maternal
                    .into_iter()
                    .chain(paternal)
                    .zip(loci.maternal.into_iter().chain(loci.paternal))
                    .filter(|(before, after)| before != after)
                    .count();
                assert_eq!(child.provenance.kin_scent_mutations().count(), changes, "seed {seed}");
                changed += changes;
                affected += usize::from(changes != 0);
                let id = OrganismId(seed + 4);
                let entity = world.spawn_social_agent(&format!("child-{seed}"), id, Vec3f::ZERO, 0.0).unwrap();
                let phenotype = child.express().unwrap();
                let newborn = WorldOrganismRecord::newborn(id, entity, child, phenotype, Tick::ZERO).unwrap();
                world.register_organism_record(newborn).unwrap();
                habitats.register_creature(id, HabitatId::DEFAULT_WILD, Tick::ZERO).unwrap();
            }
            world.replace_habitat_authority(habitats).unwrap();
            world.validate_organism_bindings().unwrap();
            tracker.sync_world_organisms(&world, false);
            tracker.sync_world_organisms(&world, false);
            let report = tracker.finalize(&config, &loaded, &world, serde_json::Value::Null, 0, 0.0);
            let counts = &report.generations.by_generation;
            let stats = &report.genetic_diversity_by_generation;
            assert_eq!(counts[0].kin_scent_mutations, Some(0));
            assert_eq!(counts[1].born, 16);
            assert_eq!(counts[1].kin_scent_mutations, Some(changed));
            assert_eq!(stats[1].kin_scent_mutations, Some(changed));
            assert_eq!(counts[1].total_mutations, stats[1].total_mutations);
            scent_changes += changed;
            all_changes += counts[1].total_mutations;

            let mut legacy = serde_json::to_value(&report).unwrap();
            legacy["generations"]["by_generation"][1].as_object_mut().unwrap().remove("kin_scent_mutations");
            legacy["genetic_diversity_by_generation"][1].as_object_mut().unwrap().remove("kin_scent_mutations");
            let restored: GenerationalSurvivorReport = serde_json::from_value(legacy).unwrap();
            assert_eq!(restored.generations.by_generation[1].kin_scent_mutations, None);
            assert_eq!(restored.genetic_diversity_by_generation[1].kin_scent_mutations, None);
            assert_eq!(restored.generations.by_generation[1].total_mutations, counts[1].total_mutations);
        }
        // 25 of 128 offspring have 27 changed alleles, on top of 1,678 other genome changes.
        assert_eq!((affected, scent_changes, all_changes), (25, 27, 1705));
    }

    #[test]
    fn retired_gpu_resident_counts_as_dead_after_the_terminal_snapshot_expires() {
        let config = CanonicalNewGameConfig::phase3(732, 2).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let game = alife_world::create_canonical_new_game(&config, &foundation).unwrap();
        let mut tracker = CohortTracker::new(&game.world);
        let founder = game.world.organism_registry().iter().next().unwrap();
        let mut final_state = *founder.biochemistry();
        final_state.tick = alife_core::Tick(42);
        final_state.body.energy = 0.0;
        tracker.observe_retirements(|id| (id == founder.organism_id()).then_some(final_state));
        tracker.observe_retirements(|_| None);
        let retired = &tracker.organisms[&founder.organism_id().raw()];
        assert_eq!(retired.death_tick, Some(42));
        assert_eq!(retired.cause_of_death, Some(DeathCause::Starvation));
        assert_eq!(tracker.organisms.values().filter(|o| o.death_tick.is_none()).count(), 1);
    }

    #[test]
    fn maturity_requires_survival_and_adult_founders_start_without_a_partner_signal() {
        let config = CanonicalNewGameConfig::phase3(2026120901, 2).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut world = alife_world::create_canonical_new_game(&config, &foundation).unwrap().world;
        let mut record = world.organism_registry().iter().next().unwrap().clone();
        let adult_tick = alife_core::Tick(
            record.birth_tick().raw() + u64::from(record.phenotype().development.maturation_duration_ticks),
        );
        assert!(reached_maturity(&record, adult_tick));
        record.mark_dead(alife_core::Tick(record.birth_tick().raw() + 1)).unwrap();
        assert!(!reached_maturity(&record, adult_tick));

        world.enable_island_v2_for_new_game().unwrap();
        let before: Vec<_> = world.organism_registry().iter().map(|r| (r.organism_id(), r.genome().clone())).collect();
        world.start_with_adult_founders().unwrap();
        world.validate_organism_bindings().unwrap();
        for (id, genome) in before {
            let record = world.organism_registry().get(id).unwrap();
            assert_eq!(record.genome(), &genome);
            assert!(reached_maturity(record, world.tick()));
            assert!(record.biochemistry().development.puberty_reached);
            assert_eq!(record.biochemistry().reproduction.mating_opportunity, 0.0);
            assert!(!record.biochemistry().reproduction.ready);
        }
        assert!(world.start_with_adult_founders().is_err());
    }

    #[test]
    fn island_replaces_lost_food_and_toys_for_hungry_founders() {
        let config = CanonicalNewGameConfig::phase3(2026120901, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut game = alife_world::create_canonical_new_game(&config, &foundation).unwrap();
        game.world.enable_island_v2_for_new_game().unwrap();
        for founder in game.receipt.founders {
            game.world
                .apply_organism_chemical_overrides(
                    founder.organism_id,
                    &alife_core::ChemicalOverrides { hunger: Some(0.85), ..Default::default() },
                )
                .unwrap();
        }
        let mut tracker = CohortTracker::new(&game.world);
        assert_eq!(tracker.initial_edible_foods, 476);
        assert_eq!(game.world.island_hatch_limit(), Some(alife_world::DEFAULT_ISLAND_HATCH_LIMIT));
        game.world.set_island_hatch_limit(0);
        tracker.observe_tick(&game.world, &[]);
        assert_eq!(tracker.ticks_at_hatch_limit, 1);
        assert_eq!(tracker.ticks_with_ready_eggs_at_limit, 0);
        game.world.set_island_hatch_limit(alife_world::MAX_ISLAND_HATCH_LIMIT);
        tracker.observe_tick(&game.world, &[]);
        assert_eq!(tracker.ticks_at_hatch_limit, 1);
        let count = game.world.object_count();
        tracker.provision_island(&mut game.world, true).unwrap();
        assert_eq!(game.world.object_count(), count);
        assert!(tracker.placed_supplies.is_empty());
        // Deplete the nursery before testing the assisted replacement path.
        let center = alife_world::NURSERY_CENTER;
        for item in game.world.object_snapshots() {
            let mut at = item.position;
            if is_edible_food(&game.world, &item) && (at.x - center.x).hypot(at.z - center.z) < 12.0 {
                at.x += 30.0;
                game.world.editor_move_object(item.id, at).unwrap();
            }
        }
        let mut tracker = CohortTracker::new(&game.world);
        tracker.provision_island(&mut game.world, false).unwrap();
        let initial = tracker.supplies.clone().unwrap();
        assert!(initial.food_replenishments > 0 && initial.toy_replenishments > 0);
        for ((_, food), item) in &tracker.placed_supplies {
            if *food {
                assert!(game.world.island_food(*item).is_some());
            }
            game.world.editor_remove_object(*item).unwrap();
        }
        tracker.provision_island(&mut game.world, false).unwrap();
        tracker.observe_tick(&game.world, &[]);
        let after = tracker.supplies.unwrap();
        assert!(after.food_replenishments > initial.food_replenishments);
        assert!(after.toy_replenishments > initial.toy_replenishments);
        assert_eq!(after.founder_access.len(), 4);
        for a in after.founder_access.values() {
            assert_eq!(a.peak_hunger, 0.85);
            assert_eq!((a.meals_eaten, a.last_meal_tick), (0, None));
            assert_eq!((a.puberty_tick, a.ready_ticks), (None, 0));
            assert_eq!((a.hungry_ticks, a.hungry_ticks_with_food, a.ticks_without_toy), (2, 2, 0));
        }
    }

    #[test]
    fn death_cause_classification_distinguishes_physiology() {
        assert_eq!(classify_death_cause(0.0, 0.5, 0.0, 500, 30_000), DeathCause::Starvation);
        assert_eq!(classify_death_cause(0.6, 0.0, 0.7, 500, 30_000), DeathCause::Injury);
        assert_eq!(classify_death_cause(0.6, 0.0, 0.1, 20_000, 30_000), DeathCause::OldAge);
    }

    #[test]
    fn trait_mean_std_and_graduation_criteria_report_honestly() {
        let stats = mean_std(&[0.2, 0.4, 0.6, 0.8]);
        assert!((stats.mean - 0.5).abs() < 1e-9);
        assert!((stats.std - 0.223_606_797_7).abs() < 1e-6);

        let thresholds = GraduationThresholds::default();
        let failing_gens = GenerationCounts {
            gen1_founders: 4,
            gen2_born: 1,
            gen2_reached_puberty: 0,
            gen2_matured: 0,
            gen3_born: 0,
            alive_at_end: 4,
            dead_at_end: 0,
            max_generation_reached: 2,
            by_generation: Vec::new(),
        };
        let eco = EcologySummary {
            island_supplies: None,
            initial_edible_foods: 14,
            final_edible_foods: 14,
            resources_regrown: 2,
            world_objects_at_end: 100,
            ecology_collapsed: false,
        };
        let (passed, criteria) = evaluate_graduation_criteria(&thresholds, &failing_gens, &eco, &[]);
        assert!(!passed);
        assert!(criteria.iter().any(|c| c.name == "gen2_born" && !c.passed));
        assert!(criteria.iter().any(|c| c.name == "gen3_born" && !c.passed));

        let passing_gens = GenerationCounts {
            gen1_founders: 4,
            gen2_born: 3,
            gen2_reached_puberty: 2,
            gen2_matured: 2,
            gen3_born: 1,
            alive_at_end: 6,
            dead_at_end: 2,
            max_generation_reached: 3,
            by_generation: Vec::new(),
        };
        let (passed, _) = evaluate_graduation_criteria(&thresholds, &passing_gens, &eco, &[]);
        assert!(passed);
    }

    #[test]
    fn guided_pregnancy_is_research_even_if_no_repair_was_needed() {
        let mut config = GenerationalSurvivorConfig::new(PathBuf::new());
        let mut world = HeadlessWorld::new(21419);
        world.enable_island_v2_for_new_game().unwrap();
        assert!(config.eligible_for_graduation(&world));
        config.guided_evolution = true;
        assert!(!config.eligible_for_graduation(&world));
        world.enable_guided_evolution_for_new_game().unwrap();
        assert_eq!(world.guided_evolution_stats().unwrap().restored_circuits, 0);
        assert!(!config.eligible_for_graduation(&world));
        config.guided_evolution = false;
        assert!(!config.eligible_for_graduation(&world));
    }

    #[test]
    fn cpu_cohorts_cannot_claim_gpu_learning_evidence() {
        let mut config = GenerationalSurvivorConfig::new(PathBuf::new());
        assert!(!config.observe_learning);
        config.backend = ExecutionBackendMode::CpuOptIn;
        config.observe_learning = true;
        let error = run_generational_survivor_eval(&config).unwrap_err();
        assert_eq!(error.to_string(), "--observe-learning requires GPU authority");
    }

    #[test]
    fn individual_eat_telemetry_tracks_failure_reasons_pickups_and_backward_serde() {
        let config = CanonicalNewGameConfig::phase3(2026122201, 2).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let game = alife_world::create_canonical_new_game(&config, &foundation).unwrap();
        let organism_id = game.receipt.founders[0].organism_id;
        let target = alife_core::WorldEntityId(99);
        let mut tracker = CohortTracker::new(&game.world);

        let channel = |motor: alife_core::MotorChannel, primitive: alife_core::ActionId| {
            alife_core::ChannelCommand::new(
                motor,
                primitive,
                Some(alife_core::ActionTarget::new(Some(target), None)),
                alife_core::Vec3f::ZERO,
                alife_core::Intensity::new(1.0).unwrap(),
                alife_core::DurationTicks::new(1),
                0.0,
                alife_core::Confidence::new(1.0).unwrap(),
                0,
            )
            .unwrap()
        };
        let receipt = |cmd: alife_core::ChannelCommand,
                       phase: ActionPhase,
                       contact: alife_core::PhysicalContactKind,
                       grip_transfers: Vec<alife_world::GripTransfer>,
                       eat_failure: Option<EatFailureReason>| {
            alife_world::HeadlessMotorChannelReceipt {
                command: cmd,
                phase,
                grip_transfers,
                play_stimulation: 0.0,
                investigation: 0.0,
                observation: None,
                physical: alife_core::PhysicalActionOutcome {
                    contact,
                    target_entity: Some(target),
                    displacement: alife_core::Vec3f::ZERO,
                    collision_normal: None,
                    energy_cost: alife_core::NormalizedScalar::new(0.0).unwrap(),
                },
                eat_failure,
            }
        };
        let acquired = || alife_world::GripTransfer {
            object: target,
            previous_owner: None,
            new_owner: Some(organism_id),
            previous_position: alife_core::Vec3f::ZERO,
            new_position: alife_core::Vec3f::ZERO,
            kind: GripTransferKind::Acquired,
        };
        let summary_with = |seq: u64,
                            succeeded: bool,
                            contact: alife_core::PhysicalContactKind,
                            receipts: Vec<alife_world::HeadlessMotorChannelReceipt>| {
            let requested_channels = receipts.iter().map(|r| r.command.clone()).collect();
            LiveBrainTickSummary {
                schema: crate::G03_LIVE_BRAIN_LOOP_SCHEMA,
                schema_version: crate::G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
                organism_id,
                tick_before: alife_core::Tick(seq),
                tick_after: alife_core::Tick(seq + 1),
                world_tick_before: alife_core::Tick(seq),
                world_tick_after: alife_core::Tick(seq + 1),
                status: alife_core::BrainTickStatus::Normal,
                selected_action_kind: Some(ActionKind::Interact),
                selected_action_id: Some(HeadlessActionIds::EAT),
                target_entity: Some(target),
                patch_sealed: true,
                patch_sequence_id: Some(seq),
                patch_success: Some(succeeded),
                physical_contact: Some(contact),
                action_failure: None,
                motor_execution: Some(crate::LiveMotorExecutionTrace {
                    requested_channels,
                    channel_receipts: receipts,
                }),
                sealed_patch_count: 1,
                packed_record_count: 0,
                memory_updates: 0,
                topology_updates: 0,
                learning_updates: 0,
                invalid_or_rejected_action_count: u32::from(!succeeded),
                last_diagnostic: None,
                causal_stages: Vec::new(),
            }
        };

        let eat_cmd = channel(alife_core::MotorChannel::Manipulation, HeadlessActionIds::EAT);
        let grab_cmd = channel(alife_core::MotorChannel::Manipulation, HeadlessActionIds::GRAB);
        let move_cmd = channel(alife_core::MotorChannel::Locomotion, HeadlessActionIds::STEP_FORWARD);
        let no_manip_cmd = channel(alife_core::MotorChannel::Manipulation, HeadlessActionIds::NO_MANIPULATION);

        // Failed locomotion without EAT must not count as a failed eat attempt.
        let non_eat_failure = summary_with(
            1,
            false,
            alife_core::PhysicalContactKind::Blocked,
            vec![
                receipt(move_cmd.clone(), ActionPhase::Attempt, alife_core::PhysicalContactKind::Blocked, vec![], None),
                receipt(no_manip_cmd, ActionPhase::Completed, alife_core::PhysicalContactKind::None, vec![], None),
            ],
        );
        // Distinct failed EAT reasons (including locomotion success + EAT failure, and None -> other fallback).
        let fail_out_of_reach = summary_with(
            2,
            false,
            alife_core::PhysicalContactKind::None,
            vec![
                receipt(move_cmd, ActionPhase::Completed, alife_core::PhysicalContactKind::Moved, vec![], None),
                receipt(
                    eat_cmd.clone(),
                    ActionPhase::Attempt,
                    alife_core::PhysicalContactKind::None,
                    vec![],
                    Some(EatFailureReason::FoodOutOfReach),
                ),
            ],
        );
        let fail_obstruction = summary_with(
            3,
            false,
            alife_core::PhysicalContactKind::None,
            vec![receipt(
                eat_cmd.clone(),
                ActionPhase::Attempt,
                alife_core::PhysicalContactKind::None,
                vec![],
                Some(EatFailureReason::FoodSolidObstruction),
            )],
        );
        let fail_nonfood = summary_with(
            4,
            false,
            alife_core::PhysicalContactKind::Touch,
            vec![receipt(
                eat_cmd.clone(),
                ActionPhase::Attempt,
                alife_core::PhysicalContactKind::Touch,
                vec![],
                Some(EatFailureReason::ReachableNonfood),
            )],
        );
        let fail_fallback = summary_with(
            5,
            false,
            alife_core::PhysicalContactKind::None,
            vec![receipt(eat_cmd.clone(), ActionPhase::Attempt, alife_core::PhysicalContactKind::None, vec![], None)],
        );
        // Successful EAT preparation pickup: increments eat_pickups, excludes failed_eat_attempts and meals.
        let eat_prep_pickup = summary_with(
            6,
            true,
            alife_core::PhysicalContactKind::Touch,
            vec![receipt(
                eat_cmd.clone(),
                ActionPhase::Preparation,
                alife_core::PhysicalContactKind::Touch,
                vec![acquired()],
                None,
            )],
        );
        // Multi-bite EAT completion without acquisition: increments meals only.
        let eat_bite = summary_with(
            7,
            true,
            alife_core::PhysicalContactKind::Consumed,
            vec![receipt(
                eat_cmd.clone(),
                ActionPhase::Completed,
                alife_core::PhysicalContactKind::Consumed,
                vec![],
                None,
            )],
        );
        // Future-proof single-step EAT acquiring and biting in one receipt: increments both eat_pickups and meals.
        let eat_acquire_and_bite = summary_with(
            8,
            true,
            alife_core::PhysicalContactKind::Consumed,
            vec![receipt(
                eat_cmd,
                ActionPhase::Completed,
                alife_core::PhysicalContactKind::Consumed,
                vec![acquired()],
                None,
            )],
        );
        // Non-EAT Grab pickup must not increment eat_pickups.
        let grab_pickup = summary_with(
            9,
            true,
            alife_core::PhysicalContactKind::Touch,
            vec![receipt(
                grab_cmd,
                ActionPhase::Completed,
                alife_core::PhysicalContactKind::Touch,
                vec![acquired()],
                None,
            )],
        );

        for summary in [
            non_eat_failure,
            fail_out_of_reach,
            fail_obstruction,
            fail_nonfood,
            fail_fallback,
            eat_prep_pickup,
            eat_bite,
            eat_acquire_and_bite,
            grab_pickup,
        ] {
            tracker.observe_tick(&game.world, &[summary]);
        }

        let life = &tracker.individuals[&organism_id.raw()];
        assert_eq!(life.failed_eat_attempts, 4);
        assert_eq!(life.eat_failure_counts.values().sum::<u64>(), life.failed_eat_attempts);
        assert_eq!(life.eat_failure_counts.get("food_out_of_reach"), Some(&1));
        assert_eq!(life.eat_failure_counts.get("food_solid_obstruction"), Some(&1));
        assert_eq!(life.eat_failure_counts.get("reachable_nonfood"), Some(&1));
        assert_eq!(life.eat_failure_counts.get("other"), Some(&1));
        assert_eq!(life.eat_pickups, 2);
        assert_eq!(life.meals, 2);

        // Historical JSON without eat_failure_counts / eat_pickups deserializes with backward defaults.
        let legacy: IndividualSurvival = serde_json::from_str(
            r#"{"hungry_ticks":10,"hungry_ticks_with_reachable_food":4,"failed_eat_attempts":3,"meals":2,"alive":true}"#,
        )
        .unwrap();
        assert_eq!(legacy.failed_eat_attempts, 3);
        assert!(legacy.eat_failure_counts.is_empty());
        assert_eq!(legacy.eat_pickups, 0);

        let roundtrip: IndividualSurvival = serde_json::from_str(&serde_json::to_string(life).unwrap()).unwrap();
        assert_eq!(roundtrip.failed_eat_attempts, life.failed_eat_attempts);
        assert_eq!(roundtrip.eat_failure_counts, life.eat_failure_counts);
        assert_eq!(roundtrip.eat_pickups, life.eat_pickups);
    }
}
