use alife_core::{
    BrainCapacityClass, BrainScaleTier, FoundationGeneticIdentity, FoundationWeightAsset, GenomeId, LineageId,
    OrganismId, ScaffoldContractError, SensorProfile, Tick, Vec3f, WorldEntityId,
};

use crate::{
    CreatureAppearanceGenome, CreatureMindSaveSummary, CreatureSaveState, EcologyZoneId, HabitatAuthority, HabitatId,
    HeadlessWorld, LearningTraceSaveSummary, PortableAssetDigest, TerrainZone, TerrainZoneKind, WeightLayerSaveSummary,
    WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismRecord,
};

pub const PHASE3_NEW_GAME_SCHEMA_VERSION: u16 = 1;
pub const PHASE3_DEFAULT_POPULATION: u16 = 6;
pub const PHASE3_MIN_POPULATION: u16 = 1;
pub const PHASE3_MAX_POPULATION: u16 = 8;
pub const RENDERED_PERFORMANCE_MAX_POPULATION: u16 = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalNewGameConfig {
    pub schema_version: u16,
    pub world_seed: u64,
    /// Defaults to world_seed; explicit candidate cohorts may keep one
    /// inherited graph while varying the world's deterministic seed.
    pub founder_seed_base: u64,
    pub founder_count: u16,
    pub brain_class: BrainScaleTier,
    pub sensor_profile: SensorProfile,
}

impl CanonicalNewGameConfig {
    pub fn phase3(world_seed: u64, founder_count: u16) -> Result<Self, ScaffoldContractError> {
        Self::with_population_limit(world_seed, founder_count, PHASE3_MAX_POPULATION)
    }
    pub fn rendered_performance(world_seed: u64, founder_count: u16) -> Result<Self, ScaffoldContractError> {
        Self::with_population_limit(world_seed, founder_count, RENDERED_PERFORMANCE_MAX_POPULATION)
    }
    fn with_population_limit(world_seed: u64, founder_count: u16, maximum: u16) -> Result<Self, ScaffoldContractError> {
        if world_seed == 0 || !(PHASE3_MIN_POPULATION..=maximum).contains(&founder_count) {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(Self {
            schema_version: PHASE3_NEW_GAME_SCHEMA_VERSION,
            world_seed,
            founder_seed_base: world_seed,
            founder_count,
            brain_class: BrainScaleTier::Nano512,
            sensor_profile: SensorProfile::GroundedObjectSlotsV1,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalFounderReceipt {
    pub organism_id: OrganismId,
    pub world_entity_id: WorldEntityId,
    pub genome_id: GenomeId,
    pub lineage_id: LineageId,
    pub world_label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalNewGameReceipt {
    pub schema_version: u16,
    pub world_seed: u64,
    pub requested_population: u16,
    pub founders: Vec<CanonicalFounderReceipt>,
}

#[derive(Debug, Clone)]
pub struct CanonicalNewGame {
    pub world: HeadlessWorld,
    pub creatures: Vec<CreatureSaveState>,
    pub receipt: CanonicalNewGameReceipt,
}

pub fn create_canonical_new_game(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    validate_phase3_inputs(config, foundation)?;
    create_new_game_inner(config, foundation, None, false)
}

/// Isolated renderer load fixture using ordinary, independently admitted founders.
pub fn create_canonical_render_benchmark(world_seed: u64) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let mut config = CanonicalNewGameConfig::phase3(world_seed, PHASE3_DEFAULT_POPULATION)?;
    config.founder_count = 50;
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?;
    create_new_game_inner(&config, &foundation, None, false)
}

#[cfg(test)]
#[test]
fn renderer_benchmark_has_fifty_separately_registered_nursery_residents() {
    let mut game = create_canonical_render_benchmark(9399).unwrap();
    game.world.enable_island_v2_for_new_game().unwrap();
    game.world.validate_organism_bindings().unwrap();
    assert_eq!(game.creatures.len(), 50);
    assert_eq!(game.world.organism_registry().len(), 50);
    assert!(CanonicalNewGameConfig::phase3(9399, 50).is_err());
}

/// Fresh opt-in physiology fixture. This does not admit a new neural action or
/// alter any existing founder, saved phenotype, acquired state or default recipe.
pub fn create_canonical_new_game_with_awake_rest_research_v1(
    config: &CanonicalNewGameConfig,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?;
    validate_phase3_inputs(config, &foundation)?;
    create_new_game_with_identity_and_research(
        config,
        &foundation,
        None,
        false,
        1,
        FreshRecoveryResearch::AwakeRestV1,
        None,
        false,
        FoundingBreedPlan::None,
    )
}

/// Fresh opt-in body-rate study with the existing awake-rest mechanism. Ordinary
/// births and loaded creatures retain their exact inherited chemistry and clocks.
pub fn create_canonical_new_game_with_recovery_timescale_research_v1(
    config: &CanonicalNewGameConfig,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?;
    validate_phase3_inputs(config, &foundation)?;
    create_new_game_with_identity_and_research(
        config,
        &foundation,
        None,
        false,
        1,
        FreshRecoveryResearch::TimescaleV1,
        None,
        false,
        FoundingBreedPlan::None,
    )
}

/// First-class fresh `Standard2048` sanctuary using the promoted built-in
/// `N2048` foundation asset without attaching an external candidate blob to
/// genomes. Founders and offspring compile natively from `builtin_n2048_v1`.
pub fn create_canonical_new_game_builtin_n2048(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    validate_builtin_n2048_inputs(config, foundation)?;
    create_new_game_with_identity_and_research(
        config,
        foundation,
        None,
        false,
        1,
        FreshRecoveryResearch::None,
        None,
        false,
        FoundingBreedPlan::None,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FreshRecoveryResearch {
    None,
    AwakeRestV1,
    TimescaleV1,
}

/// Distinct pre-release founding breeds that share the exact same trained
/// `Standard2048` brain while expressing different chemistry, temperament,
/// appearance hue, and heritable kin scent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FoundingChemistryBreed {
    /// Warm, social, calmer baseline settlers (terracotta palette, Hearthkin scent).
    Hearthkin,
    /// Alert, curious, independent foragers (sage-teal palette, Bramblekin scent).
    Bramblekin,
}

impl FoundingChemistryBreed {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hearthkin => "Hearthkin",
            Self::Bramblekin => "Bramblekin",
        }
    }

    pub const fn kin_scent_signature(self) -> [f32; alife_core::KIN_SCENT_CHANNELS] {
        match self {
            Self::Hearthkin => [0.88, 0.84, 0.16, 0.18],
            Self::Bramblekin => [0.16, 0.18, 0.88, 0.84],
        }
    }

    pub fn lineage_id(self, world_seed: u64) -> LineageId {
        let salt = match self {
            Self::Hearthkin => 0x4845_4152_5448_0001_u64,
            Self::Bramblekin => 0x4252_414D_424C_0002_u64,
        };
        let mixed = (world_seed ^ salt).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        LineageId(if mixed == 0 { salt } else { mixed })
    }
}

/// How a fresh sanctuary assigns founding chemistry breeds across slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FoundingBreedPlan {
    /// Legacy/benchmark default: ordinary un-differentiated founders, no kin scent.
    #[default]
    None,
    /// Default player sanctuary: two rival founding clans (`Hearthkin` & `Bramblekin`)
    /// sharing the exact same trained `Standard2048` brain, with opposite-sex pairs
    /// in both clans when `founder_count >= 4`.
    RivalLineages,
    /// Single chemistry breed across all founders.
    Single(FoundingChemistryBreed),
}

impl FoundingBreedPlan {
    pub fn breed_for_slot(self, slot: u16) -> Option<FoundingChemistryBreed> {
        match self {
            Self::None => None,
            Self::Single(breed) => Some(breed),
            Self::RivalLineages => Some(match slot {
                0 | 1 => FoundingChemistryBreed::Hearthkin,
                2 | 3 => FoundingChemistryBreed::Bramblekin,
                4..=7 => {
                    if slot.is_multiple_of(2) {
                        FoundingChemistryBreed::Hearthkin
                    } else {
                        FoundingChemistryBreed::Bramblekin
                    }
                }
                _ => {
                    if (slot / 2).is_multiple_of(2) {
                        FoundingChemistryBreed::Hearthkin
                    } else {
                        FoundingChemistryBreed::Bramblekin
                    }
                }
            }),
        }
    }
}

/// Apply a chemistry-driven founding breed onto a founder genome without altering
/// its brain architecture, weights, sleep trigger, or inherited wiring.
pub fn apply_founding_chemistry_breed(
    genome: &mut alife_core::CreatureGenome,
    breed: FoundingChemistryBreed,
    world_seed: u64,
) -> Result<(), ScaffoldContractError> {
    use alife_core::{ContinuousLocus, KinScentLoci};
    genome.lineage_id = breed.lineage_id(world_seed);
    match breed {
        FoundingChemistryBreed::Hearthkin => {
            genome.chemistry.stress_baseline = ContinuousLocus::mean(0.16, 0.22)?;
            genome.chemistry.reward_sensitivity = ContinuousLocus::mean(0.66, 0.74)?;
            genome.chemistry.bonding_sensitivity = ContinuousLocus::mean(0.72, 0.80)?;
            genome.chemistry.hormone_production = ContinuousLocus::mean(0.44, 0.52)?;
            genome.chemistry.hunger_threshold = ContinuousLocus::mean(0.40, 0.46)?;
            genome.predisposition.social_attention = ContinuousLocus::mean(0.72, 0.80)?;
            genome.predisposition.novelty_bias = ContinuousLocus::mean(0.36, 0.44)?;
            genome.body.appearance_hue = ContinuousLocus::mean(0.08, 0.14)?;
        }
        FoundingChemistryBreed::Bramblekin => {
            genome.chemistry.stress_baseline = ContinuousLocus::mean(0.34, 0.42)?;
            genome.chemistry.reward_sensitivity = ContinuousLocus::mean(0.48, 0.56)?;
            genome.chemistry.bonding_sensitivity = ContinuousLocus::mean(0.34, 0.42)?;
            genome.chemistry.hormone_production = ContinuousLocus::mean(0.58, 0.66)?;
            genome.chemistry.hunger_threshold = ContinuousLocus::mean(0.50, 0.56)?;
            genome.predisposition.social_attention = ContinuousLocus::mean(0.36, 0.44)?;
            genome.predisposition.novelty_bias = ContinuousLocus::mean(0.66, 0.74)?;
            genome.body.appearance_hue = ContinuousLocus::mean(0.46, 0.54)?;
        }
    }
    genome.kin_scent = Some(KinScentLoci::homozygous(breed.kin_scent_signature())?);
    Ok(())
}

/// Explicit N2048 experiment using the same ecology and inherited physiology.
/// The asset remains bound into each genome for archive and exact restore.
pub fn create_canonical_new_game_with_n2048_experimental_candidate(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    if !foundation.is_n2048_experimental_graph() {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    create_n2048_candidate_inner(config, foundation)
}

pub fn create_canonical_new_game_with_n2048_candidate(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    if foundation.is_n2048_experimental_graph() {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    create_n2048_candidate_inner(config, foundation)
}

/// Start new lives with the input coordinates that the trained weights learned.
/// The checkpoint's personal experience and body state stay with its owner.
pub fn create_canonical_new_game_with_n2048_checkpoint(
    config: &CanonicalNewGameConfig,
    inputs: &alife_core::PhenotypeCompilerInputs,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    create_canonical_new_game_with_n2048_germline(config, inputs, None, None)
}

#[derive(Clone, Copy)]
struct CheckpointBrain<'a> {
    source: &'a alife_core::BrainGenome,
    donor: Option<&'a alife_core::CreatureGenome>,
    wiring: Option<&'a std::sync::Arc<alife_core::dendritic::InheritedNeuralWiring>>,
}

impl CheckpointBrain<'_> {
    fn bind(
        self,
        mut genome: alife_core::CreatureGenome,
        foundation: &FoundationWeightAsset,
    ) -> Result<alife_core::CreatureGenome, ScaffoldContractError> {
        let Self { source, donor, wiring } = self;
        if source.brain_class_id != BrainCapacityClass::N2048_ID {
            return Err(ScaffoldContractError::IncompatibleGeneticClass);
        }
        if !foundation.is_n2048_experimental_graph() {
            genome.n2048_sensor_layout_seed = Some(source.seeds.sensor_layout_seed);
        }
        if let Some(donor) = donor {
            inherit_brain_loci(&mut genome, donor);
        } else {
            genome.brain.inherit_allocation(source.neural_allocation)?;
            genome.inherit_receptor_counts(&source.sensor_layout)?;
            // Preserve the ordinary two founder copies when they already
            // express the requested value. An expressed-only handoff
            // cannot tell us which other allele combinations produced it.
            let set = |gene: &mut alife_core::ContinuousLocus, value: f32| -> Result<(), ScaffoldContractError> {
                if gene.expressed()? != value {
                    *gene = alife_core::ContinuousLocus::mean(value, value)?;
                }
                Ok(())
            };
            set(&mut genome.predisposition.reflex_strength, source.innate_priority.reflex_strength)?;
            set(&mut genome.predisposition.food_attraction, source.innate_priority.food_attraction)?;
            set(&mut genome.predisposition.hazard_aversion, source.innate_priority.hazard_aversion)?;
            let masks = &source.plasticity_mask.projection_masks;
            if let Some(first) = masks.first() {
                if masks.iter().all(|m| {
                    m.learning_rate_scale == first.learning_rate_scale
                        && m.plasticity_enabled == (first.learning_rate_scale.raw() > 0.0)
                }) {
                    set(&mut genome.brain.plasticity, first.learning_rate_scale.raw())?;
                }
            }
            let inherited = &mut genome.brain.construction;
            inherited.maternal_architecture = *source.cognitive_architecture();
            inherited.paternal_architecture = *source.cognitive_architecture();
            inherited.maternal_learning = *source.plasticity_parameters();
            inherited.paternal_learning = *source.plasticity_parameters();
            inherited.maternal_distance_gain = source.procedural_distance_gain;
            inherited.paternal_distance_gain = source.procedural_distance_gain;
        }
        let inherited = &mut genome.brain.construction;
        let count = wiring.map_or(0, |w| w.dendritic_branches.branches().len());
        inherited.n2048_germline_branches =
            Some(u16::try_from(count).map_err(|_| ScaffoldContractError::PhenotypeCompile)?);
        inherited.inherited_wiring = wiring.cloned();
        genome.bind_newborn_foundation()
    }
}

/// Preserve both homologs when the donor is available. Older checkpoints may
/// only supply expressed compiler inputs and a separate V11 wiring asset.
pub fn create_canonical_new_game_with_n2048_germline(
    config: &CanonicalNewGameConfig,
    inputs: &alife_core::PhenotypeCompilerInputs,
    donor: Option<&alife_core::CreatureGenome>,
    wiring: Option<&alife_core::dendritic::InheritedNeuralWiring>,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    create_canonical_new_game_with_n2048_germline_and_breeds(
        config,
        inputs,
        donor,
        wiring,
        FoundingBreedPlan::None,
        false,
    )
}

/// Start a certified `Standard2048` sanctuary (or rendered performance cohort)
/// sharing the exact same trained germline brain while optionally differentiating
/// founders into chemistry-driven rival lineages (`Hearthkin` & `Bramblekin`).
pub fn create_canonical_new_game_with_n2048_germline_and_breeds(
    config: &CanonicalNewGameConfig,
    inputs: &alife_core::PhenotypeCompilerInputs,
    donor: Option<&alife_core::CreatureGenome>,
    wiring: Option<&alife_core::dendritic::InheritedNeuralWiring>,
    breeds: FoundingBreedPlan,
    rendered_cohort: bool,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let foundation = inputs.n2048_candidate_asset().ok_or(ScaffoldContractError::PhenotypeCompile)?;
    if rendered_cohort {
        CanonicalNewGameConfig::rendered_performance(config.world_seed, config.founder_count)?;
        let single = CanonicalNewGameConfig { founder_count: 1, ..*config };
        validate_n2048_inputs(&single, foundation)?;
    } else {
        validate_n2048_inputs(config, foundation)?;
    }
    let source = inputs.genome();
    if let Some(donor) = donor {
        if donor.express()?.brain_genome != *source {
            return Err(ScaffoldContractError::IncompatibleGeneticClass);
        }
    }
    // Copy the immutable branch input vectors once per batch. Each newborn
    // still validates and binds its own genome against this template.
    let wiring = source.inherited_wiring.as_deref().or(wiring).cloned().map(std::sync::Arc::new);
    create_new_game_with_identity_and_research(
        config,
        foundation,
        None,
        false,
        1,
        FreshRecoveryResearch::None,
        Some(CheckpointBrain { source, donor, wiring: wiring.as_ref() }),
        true,
        breeds,
    )
}

fn create_n2048_candidate_inner(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    validate_n2048_inputs(config, foundation)?;
    create_new_game_inner(config, foundation, None, false)
}

fn validate_builtin_n2048_inputs(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<(), ScaffoldContractError> {
    let mut expected = CanonicalNewGameConfig::phase3(config.world_seed, config.founder_count)?;
    expected.brain_class = BrainScaleTier::Standard2048;
    expected.founder_seed_base = config.founder_seed_base;
    expected.sensor_profile = config.sensor_profile;
    let builtin = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
    if config.founder_seed_base == 0
        || *config != expected
        || foundation.is_n2048_experimental_graph()
        || foundation.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID
        || foundation != &builtin
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    foundation.encode_canonical()?;
    Ok(())
}

fn validate_n2048_inputs(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<(), ScaffoldContractError> {
    let mut expected = CanonicalNewGameConfig::phase3(config.world_seed, config.founder_count)?;
    expected.brain_class = BrainScaleTier::Standard2048;
    expected.founder_seed_base = config.founder_seed_base;
    expected.sensor_profile = foundation.manifest().sensor_profile();
    if config.founder_seed_base == 0
        || *config != expected
        || foundation.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID
        || foundation.manifest().sensor_profile() != config.sensor_profile
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    foundation.encode_canonical()?;
    Ok(())
}

/// Explicit production-rendered workload with ordinary shared ecology and
/// independently initialized residents. Normal New Game keeps its own cap.
pub fn create_canonical_rendered_performance_cohort(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
    candidate: Option<&alife_core::Nano512ActionCreditCandidateV2>,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    CanonicalNewGameConfig::rendered_performance(config.world_seed, config.founder_count)?;
    let single = CanonicalNewGameConfig { founder_count: 1, ..*config };
    let attach_n2048_candidate = match config.brain_class {
        BrainScaleTier::Nano512 => {
            validate_phase3_inputs(&single, foundation)?;
            if candidate.is_some_and(|asset| asset.source().sensor_profile() != config.sensor_profile) {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            false
        }
        BrainScaleTier::Standard2048 if candidate.is_none() => {
            if foundation.manifest().sensor_profile() != config.sensor_profile {
                validate_builtin_n2048_inputs(&single, foundation)?;
                false
            } else {
                validate_n2048_inputs(&single, foundation)?;
                true
            }
        }
        _ => return Err(ScaffoldContractError::PhenotypeCompile),
    };
    create_new_game_with_identity_and_research(
        config,
        foundation,
        candidate,
        false,
        1,
        FreshRecoveryResearch::None,
        None,
        attach_n2048_candidate,
        FoundingBreedPlan::None,
    )
}

/// Explicit offline group of fifty newborns sharing one inherited neural policy.
/// Each has a distinct organism/body/chemistry/memory identity. The ordinary
/// New Game population limit is unchanged; this is a training admission only.
pub fn create_canonical_foundation_training_group(
    world_seed: u64,
    founder_seed_base: u64,
    foundation: &FoundationWeightAsset,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let mut config = CanonicalNewGameConfig::phase3(world_seed, 1)?;
    if foundation.is_n2048_experimental_graph()
        || founder_seed_base == 0
        || foundation.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    foundation.encode_canonical()?;
    config.founder_count = 50;
    config.founder_seed_base = founder_seed_base;
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = foundation.manifest().sensor_profile();
    create_new_game_inner(&config, foundation, None, true)
}

/// Explicit experimental founder: candidate cognition and inherited pain sensing
/// from birth. This does not change builtin admission or copy acquired state.
pub fn create_canonical_new_game_with_nociceptive_candidate(
    config: &CanonicalNewGameConfig,
    candidate: &alife_core::Nano512ActionCreditCandidateV2,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?;
    validate_phase3_inputs(config, &foundation)?;
    if candidate.source().sensor_profile() != config.sensor_profile {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    create_new_game_inner(config, &foundation, Some(candidate), false)
}

fn create_new_game_inner(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
    candidate: Option<&alife_core::Nano512ActionCreditCandidateV2>,
    training_group: bool,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    create_new_game_with_identity(config, foundation, candidate, training_group, 1)
}

/// Explicit offline new individual, with the usual newborn biology/ecology.
/// Identity is allocated by the training lineage owner, never reused from a save.
pub fn create_canonical_training_new_life(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
    organism_id: OrganismId,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    if organism_id.raw() == 0 || config.founder_count != 1 {
        return Err(ScaffoldContractError::InvalidId);
    }
    // Apply the ordinary candidate admission before allocating a new identity.
    create_canonical_new_game_with_n2048_candidate(config, foundation)?;
    create_new_game_with_identity(config, foundation, None, false, organism_id.raw())
}

fn create_new_game_with_identity(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
    candidate: Option<&alife_core::Nano512ActionCreditCandidateV2>,
    training_group: bool,
    first_organism_id: u64,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    create_new_game_with_identity_and_research(
        config,
        foundation,
        candidate,
        training_group,
        first_organism_id,
        FreshRecoveryResearch::None,
        None,
        config.brain_class == BrainScaleTier::Standard2048,
        FoundingBreedPlan::None,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_new_game_with_identity_and_research(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
    candidate: Option<&alife_core::Nano512ActionCreditCandidateV2>,
    training_group: bool,
    first_organism_id: u64,
    recovery_research: FreshRecoveryResearch,
    checkpoint: Option<CheckpointBrain<'_>>,
    attach_n2048_candidate: bool,
    breeds: FoundingBreedPlan,
) -> Result<CanonicalNewGame, ScaffoldContractError> {
    let manifest = foundation.manifest();
    let foundation_identity = FoundationGeneticIdentity::new(
        manifest.foundation_id().raw(),
        u16::try_from(manifest.foundation_version().raw()).map_err(|_| ScaffoldContractError::InvalidId)?,
        manifest.compatibility_family_id().raw(),
        config.brain_class.default_class_id(),
    )?;
    let mut world = HeadlessWorld::new(config.world_seed);
    let mut habitats = HabitatAuthority::default();
    let count = usize::from(config.founder_count);
    let mut slots = Vec::with_capacity(count);
    for slot in 0..config.founder_count {
        let ordinal = u64::from(slot) + 1;
        let organism_id =
            OrganismId(first_organism_id.checked_add(u64::from(slot)).ok_or(ScaffoldContractError::InvalidId)?);
        let founder_seed = config
            .founder_seed_base
            .checked_mul(16)
            .and_then(|seed| seed.checked_add(if training_group { 1 } else { ordinal }))
            .ok_or(ScaffoldContractError::InvalidId)?;
        let world_label = format!("founder-{ordinal:02}");
        let position = if training_group {
            Vec3f::new((f32::from(slot % 10) - 4.5) * 24.0, (f32::from(slot / 10) - 2.0) * 24.0, 0.0)
        } else if config.founder_count > PHASE3_MAX_POPULATION {
            // Stagger residents for a dense local view, with several out to LOD1
            // and LOD2 distances. Slot zero remains the Nursery anchor.
            let col = f32::from(slot % 10);
            let row = f32::from(slot / 10);
            let depth = [0., -3.2, -6.4, -32., -88.][usize::from(slot / 10)];
            Vec3f::new(col * 2.5 - row * 2.0, depth, 0.)
        } else {
            founder_position(slot)
        };
        let world_entity_id = world.spawn_social_agent(&world_label, organism_id, position, 0.0)?;
        slots.push(PreparedFounderSlot { slot, organism_id, founder_seed, world_label, world_entity_id });
    }
    let built = build_founder_slots(
        &slots,
        config,
        foundation_identity,
        foundation,
        candidate,
        recovery_research,
        checkpoint,
        attach_n2048_candidate,
        breeds,
    )?;
    let mut creatures: Vec<CreatureSaveState> = Vec::with_capacity(count);
    let mut founders = Vec::with_capacity(count);
    for (slot_meta, (mut record, mut creature)) in slots.into_iter().zip(built) {
        // Give each fresh founder pair a chance to reproduce. The first sex
        // is seed-derived. Offspring roll independently at conception.
        if !training_group && slot_meta.slot % 2 == 1 {
            creature.appearance =
                creature.appearance.complement_founder(creatures[usize::from(slot_meta.slot - 1)].appearance);
        }
        record.birth_appearance = Some(creature.appearance);
        let receipt = CanonicalFounderReceipt {
            organism_id: slot_meta.organism_id,
            world_entity_id: slot_meta.world_entity_id,
            genome_id: record.genome().id,
            lineage_id: record.genome().lineage_id,
            world_label: slot_meta.world_label,
        };
        world.register_organism_record(record)?;
        habitats
            .register_creature(slot_meta.organism_id, HabitatId::DEFAULT_WILD, Tick::ZERO)
            .map_err(|_| ScaffoldContractError::InvalidId)?;
        creatures.push(creature);
        founders.push(receipt);
    }
    world.replace_habitat_authority(habitats).map_err(|_| ScaffoldContractError::InvalidId)?;
    spawn_phase3_ecology(&mut world)?;
    if training_group {
        // Ordinary physical walls prevent accidental competition between plots.
        let mut obstacles = Vec::new();
        for founder in &founders {
            let p = world.entity(founder.world_entity_id).ok_or(ScaffoldContractError::InvalidId)?.position;
            // Terrain admission converts legacy X/Y into grounded X/Z.
            let (x, z) = (p.x, p.y);
            obstacles.extend([
                [x - 8.2, z - 8.2, x - 7.8, z + 8.2, 0.0, 3.0],
                [x + 7.8, z - 8.2, x + 8.2, z + 8.2, 0.0, 3.0],
                [x - 8.2, z - 8.2, x + 8.2, z - 7.8, 0.0, 3.0],
                [x - 8.2, z + 7.8, x + 8.2, z + 8.2, 0.0, 3.0],
            ]);
        }
        world.enable_terrain_for_new_game(
            crate::WorldTerrain::new(
                crate::TerrainData {
                    width: 2,
                    depth: 2,
                    origin_x: -256.0,
                    origin_z: -256.0,
                    spacing: 512.0,
                    heights: vec![0.0; 4],
                    obstacles,
                    water_level: None,
                },
                crate::LocomotionLimits::default(),
            )?,
            Vec3f::ZERO,
        )?;
        // A shared habitat, with distinct local starting scenes. No success
        // labels or scores enter perception; all resources are ordinary objects.
        for founder in &founders {
            let position = world.entity(founder.world_entity_id).ok_or(ScaffoldContractError::InvalidId)?.position;
            let angle =
                ((config.world_seed ^ founder.organism_id.raw().wrapping_mul(0x9e3779b9)) % 6283) as f32 / 1000.0;
            let distance = 0.6
                + ((config.world_seed.rotate_left(17) ^ founder.organism_id.raw().wrapping_mul(7919)) % 1800) as f32
                    / 1000.0;
            let food = world.editor_spawn_object(WorldEditorSpawnSpec {
                label: format!("group-food-{}", founder.organism_id.raw()),
                kind: WorldObjectKind::Food,
                organism_id: None,
                position: Vec3f::new(
                    position.x + distance * angle.cos(),
                    position.y,
                    position.z + distance * angle.sin(),
                ),
                nutrition: 0.65,
                hazard_pain: 0.0,
                radius: 0.45,
                token_id: None,
            })?;
            world
                .set_food_variety(food, crate::FoodVariety::from_seed(config.world_seed ^ founder.organism_id.raw()))?;
            if founder.organism_id.raw() % 3 == 0 {
                world.editor_spawn_object(WorldEditorSpawnSpec {
                    label: format!("group-hazard-{}", founder.organism_id.raw()),
                    kind: WorldObjectKind::Hazard,
                    organism_id: None,
                    position: Vec3f::new(position.x - angle.sin() * 3.0, 0.0, position.z + angle.cos() * 3.0),
                    nutrition: 0.0,
                    hazard_pain: 0.12,
                    radius: 0.5,
                    token_id: None,
                })?;
            } else {
                world.spawn_toy(
                    &format!("group-toy-{}", founder.organism_id.raw()),
                    Vec3f::new(position.x - angle.cos() * 2.5, 0.0, position.z - angle.sin() * 2.5),
                    founder.organism_id.raw() % 2 == 0,
                )?;
            }
        }
    }
    Ok(CanonicalNewGame {
        world,
        creatures,
        receipt: CanonicalNewGameReceipt {
            schema_version: PHASE3_NEW_GAME_SCHEMA_VERSION,
            world_seed: config.world_seed,
            requested_population: config.founder_count,
            founders,
        },
    })
}

/// Canonical first generation, for both a new island and a new Studio family.
pub(crate) fn fresh_founder_genome(
    seed: u64,
    foundation: FoundationGeneticIdentity,
) -> Result<alife_core::CreatureGenome, ScaffoldContractError> {
    let mut genome = alife_core::CreatureGenome::early_mammal_founder(seed, foundation)?;
    // Founder reserve economics are inherited biology. The allele midpoint
    // expresses ~1/400 legacy turnover, with ordinary recombination later.
    let turnover_log2 = (1.0_f32 / 400.0).log2();
    genome.body.metabolic_turnover_log2 =
        alife_core::ContinuousLocus::with_bounds(turnover_log2 - 0.1, turnover_log2 + 0.1, -10.0, 0.0, 0.5)?;
    calibrate_inherited_founder_biochemistry(&mut genome)?;
    enable_inherited_newborn_nociception(&mut genome)?;
    Ok(genome)
}

/// Preserve the neural decoder and receptor layout without transferring
/// acquired state or the donor's endocrine and social dispositions.
pub(crate) fn inherit_brain_loci(genome: &mut alife_core::CreatureGenome, donor: &alife_core::CreatureGenome) {
    genome.brain = donor.brain.clone();
    genome.body.sensory_acuity = donor.body.sensory_acuity;
    genome.predisposition.reflex_strength = donor.predisposition.reflex_strength;
    genome.predisposition.food_attraction = donor.predisposition.food_attraction;
    genome.predisposition.hazard_aversion = donor.predisposition.hazard_aversion;
    // Birth seed selects which homolog supplies linked layouts and decoder policies.
    if (donor.conception_seed ^ genome.conception_seed) & 1 != 0 {
        let c = &mut genome.brain.construction;
        std::mem::swap(&mut c.maternal_architecture, &mut c.paternal_architecture);
        std::mem::swap(&mut c.maternal_learning, &mut c.paternal_learning);
    }
}

fn calibrate_inherited_founder_biochemistry(
    genome: &mut alife_core::CreatureGenome,
) -> Result<(), ScaffoldContractError> {
    use alife_core::{AlleleSide, BiochemicalTargetLocus};
    let graph = genome.chemistry.graph.expressed();
    let repair_receptor = graph
        .receptors()
        .iter()
        .position(|receptor| receptor.target == BiochemicalTargetLocus::OrganRepair)
        .ok_or(ScaffoldContractError::PhenotypeCompile)?;
    for allele in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            // Repair remains reserve-paid and damage-limited after acute pain
            // fades (including during Rest); it cannot heal without reserve.
            .with_receptor_nominal(allele, repair_receptor, 0.02)?;
    }
    for allele in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            .with_waking_recovery(allele)?
            .with_health_distress(allele)?
            .with_player_reward(allele)?
            .with_social_disapproval_v1(allele)?
            .with_play_stimulation(allele)?;
    }
    genome.chemistry.graph.calibrate_founder_signals()
}

fn enable_inherited_newborn_nociception(genome: &mut alife_core::CreatureGenome) -> Result<(), ScaffoldContractError> {
    use alife_core::{AlleleSide, BiochemicalDriveChannel, BiochemicalSourceLocus, BiochemicalTargetLocus};
    let graph = genome.chemistry.graph.expressed();
    let pain = graph
        .receptors()
        .iter()
        .find(|receptor| receptor.target == BiochemicalTargetLocus::Drive(BiochemicalDriveChannel::Pain))
        .ok_or(ScaffoldContractError::PhenotypeCompile)?
        .source;
    let emitter = graph
        .emitters()
        .iter()
        .position(|emitter| emitter.source == BiochemicalSourceLocus::Damage && emitter.target == pain)
        .ok_or(ScaffoldContractError::PhenotypeCompile)?;
    for allele in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome.chemistry.graph.clone().with_emitter_expression_floor(allele, emitter, 1.0)?;
    }
    Ok(())
}

fn spawn_phase3_ecology(world: &mut HeadlessWorld) -> Result<(), ScaffoldContractError> {
    let meadow = EcologyZoneId(1);
    world.add_terrain_zone(TerrainZone::new(
        meadow,
        "founder-meadow",
        TerrainZoneKind::Meadow,
        Vec3f::ZERO,
        12.0,
        0.8,
        0.0,
    )?)?;
    let food_id = world.editor_spawn_object(WorldEditorSpawnSpec {
        label: "food-01".to_string(),
        kind: WorldObjectKind::Food,
        organism_id: None,
        position: founder_position(0),
        nutrition: 0.65,
        hazard_pain: 0.0,
        radius: 0.45,
        token_id: None,
    })?;
    world.set_food_variety(food_id, crate::FoodVariety::from_seed(world.seed()))?;
    world.track_resource_lifecycle(food_id, meadow, 48, 240)?;
    world.spawn_toy("meadow-ball", Vec3f::new(4.0, 0.0, 0.0), true)?;
    world.spawn_toy("meadow-activity-toy", Vec3f::new(-4.0, 0.0, 0.0), false)?;
    world.editor_spawn_object(WorldEditorSpawnSpec {
        label: "hazard-01".to_string(),
        kind: WorldObjectKind::Hazard,
        organism_id: None,
        position: Vec3f::new(9.0, 6.0, 0.0),
        nutrition: 0.0,
        hazard_pain: 0.12,
        radius: 0.8,
        token_id: None,
    })?;
    for (label, position) in [("obstacle-01", Vec3f::new(0.0, -7.0, 0.0)), ("obstacle-02", Vec3f::new(0.0, 7.0, 0.0))] {
        world.editor_spawn_object(WorldEditorSpawnSpec {
            label: label.to_string(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 1.1,
            token_id: None,
        })?;
    }
    Ok(())
}

fn validate_phase3_inputs(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> Result<(), ScaffoldContractError> {
    let mut canonical = CanonicalNewGameConfig::phase3(config.world_seed, config.founder_count)?;
    if !matches!(config.sensor_profile, SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainVisionV1) {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    canonical.sensor_profile = config.sensor_profile;
    if *config != canonical || foundation != &FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)? {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    Ok(())
}

fn founder_position(slot: u16) -> Vec3f {
    let (within_ring, ring_capacity, radius) = match slot {
        0..=7 => (slot, PHASE3_MAX_POPULATION, 3.0),
        8..=23 => (slot - 8, 16, 6.0),
        _ => (slot - 24, 26, 9.0),
    };
    let angle = f32::from(within_ring) * core::f32::consts::TAU / f32::from(ring_capacity);
    Vec3f::new(angle.cos() * radius, angle.sin() * radius, 0.0)
}

fn initial_creature_save(
    record: &WorldOrganismRecord,
    slot: u16,
    founder_seed: u64,
    brain_class: BrainScaleTier,
) -> Result<CreatureSaveState, ScaffoldContractError> {
    let biochemistry = record.biochemistry();
    let genome_bytes = serde_json::to_vec(record.genome()).map_err(|_| ScaffoldContractError::InvalidId)?;
    Ok(CreatureSaveState {
        organism_id: record.organism_id(),
        genome_id: record.genome().id,
        brain_class,
        development_tick: biochemistry.development.last_update_tick,
        appearance: CreatureAppearanceGenome::founder_for_species(
            u8::try_from(slot).map_err(|_| ScaffoldContractError::InvalidId)?,
            founder_seed,
        )
        .with_body_phenotype(&record.phenotype().body),
        mind: CreatureMindSaveSummary {
            tick: biochemistry.tick,
            homeostasis: biochemistry.homeostasis,
            memory_record_count: 0,
            memory_source_ids: Vec::new(),
            concept_count: 0,
            edge_count: 0,
            simplex_count: 0,
            unresolved_gap_count: 0,
            sleep_state_label: "awake".to_string(),
            diagnostics: vec!["new founder awaiting GPU admission".to_string()],
        },
        weights: WeightLayerSaveSummary {
            generated_weight_asset_id: None,
            genetic_fixed_digest: PortableAssetDigest::for_bytes(&genome_bytes).0,
            genetic_layer_mutable: false,
            lifetime_consolidated_entries: 0,
            h_operational_entries: 0,
            h_shadow_entries: 0,
        },
        learning: LearningTraceSaveSummary {
            lifetime_learning_enabled: true,
            lamarckian_mode_enabled: false,
            last_consolidated_tick: None,
        },
        composite_genetics: None,
        lifetime_state_asset: None,
        gpu_brain: None,
    })
}

struct PreparedFounderSlot {
    slot: u16,
    organism_id: OrganismId,
    founder_seed: u64,
    world_label: String,
    world_entity_id: WorldEntityId,
}

#[allow(clippy::too_many_arguments)]
fn build_single_founder_slot(
    meta: &PreparedFounderSlot,
    config: &CanonicalNewGameConfig,
    foundation_identity: FoundationGeneticIdentity,
    foundation: &FoundationWeightAsset,
    candidate: Option<&alife_core::Nano512ActionCreditCandidateV2>,
    recovery_research: FreshRecoveryResearch,
    checkpoint: Option<CheckpointBrain<'_>>,
    attach_n2048_candidate: bool,
    breeds: FoundingBreedPlan,
) -> Result<(WorldOrganismRecord, CreatureSaveState), ScaffoldContractError> {
    let mut genome = fresh_founder_genome(meta.founder_seed, foundation_identity)?;
    if let Some(breed) = breeds.breed_for_slot(meta.slot) {
        apply_founding_chemistry_breed(&mut genome, breed, config.world_seed)?;
    }
    if recovery_research != FreshRecoveryResearch::None {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .with_awake_rest_recovery_v1(alife_core::AlleleSide::Maternal)?
            .with_awake_rest_recovery_v1(alife_core::AlleleSide::Paternal)?;
    }
    if recovery_research == FreshRecoveryResearch::TimescaleV1 {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .with_recovery_timescale_v1(alife_core::AlleleSide::Maternal)?
            .with_recovery_timescale_v1(alife_core::AlleleSide::Paternal)?;
    }
    if let Some(candidate) = candidate {
        genome = genome.with_nano512_action_credit_candidate(candidate.clone())?;
    }
    if config.brain_class == BrainScaleTier::Standard2048 && attach_n2048_candidate {
        genome = genome.with_n2048_foundation_candidate(foundation.clone())?;
        if let Some(origin) = checkpoint {
            genome = origin.bind(genome, foundation)?;
        }
    }
    let phenotype = genome.express()?;
    let record = WorldOrganismRecord::newborn(meta.organism_id, meta.world_entity_id, genome, phenotype, Tick::ZERO)
        .map_err(|_| ScaffoldContractError::InvalidId)?;
    let creature = initial_creature_save(&record, meta.slot, meta.founder_seed, config.brain_class)?;
    Ok((record, creature))
}

#[allow(clippy::too_many_arguments)]
fn build_founder_slots(
    slots: &[PreparedFounderSlot],
    config: &CanonicalNewGameConfig,
    foundation_identity: FoundationGeneticIdentity,
    foundation: &FoundationWeightAsset,
    candidate: Option<&alife_core::Nano512ActionCreditCandidateV2>,
    recovery_research: FreshRecoveryResearch,
    checkpoint: Option<CheckpointBrain<'_>>,
    attach_n2048_candidate: bool,
    breeds: FoundingBreedPlan,
) -> Result<Vec<(WorldOrganismRecord, CreatureSaveState)>, ScaffoldContractError> {
    let workers =
        std::thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1).min(8).min(slots.len());
    if slots.len() < 2 || workers <= 1 {
        return slots
            .iter()
            .map(|meta| {
                build_single_founder_slot(
                    meta,
                    config,
                    foundation_identity,
                    foundation,
                    candidate,
                    recovery_research,
                    checkpoint,
                    attach_n2048_candidate,
                    breeds,
                )
            })
            .collect();
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    type FounderSlotResult = Result<(WorldOrganismRecord, CreatureSaveState), ScaffoldContractError>;
    let next_index = AtomicUsize::new(0);
    let earliest_err = AtomicUsize::new(slots.len());
    let mut results: Vec<Option<FounderSlotResult>> = (0..slots.len()).map(|_| None).collect();
    let run_worker = || -> Vec<(usize, FounderSlotResult)> {
        let mut local = Vec::new();
        loop {
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= slots.len() || idx >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            let built = build_single_founder_slot(
                &slots[idx],
                config,
                foundation_identity,
                foundation,
                candidate,
                recovery_research,
                checkpoint,
                attach_n2048_candidate,
                breeds,
            );
            if built.is_err() {
                earliest_err.fetch_min(idx, Ordering::AcqRel);
            }
            local.push((idx, built));
        }
        local
    };
    let per_worker = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        for _ in 0..workers - 1 {
            handles.push(scope.spawn(run_worker));
        }
        let mut collected = run_worker();
        for handle in handles {
            collected.extend(handle.join().expect("new game founder staging worker panicked"));
        }
        collected
    });
    for (idx, item) in per_worker {
        results[idx] = Some(item);
    }
    let mut ordered = Vec::with_capacity(slots.len());
    for slot in results {
        ordered.push(slot.expect("every founder slot before the first error was built")?);
    }
    Ok(ordered)
}

#[cfg(test)]
mod parallel_founder_staging_tests {
    use super::*;

    use std::sync::Arc;

    use alife_core::{dendritic::InheritedNeuralWiring, CreatureGenome, PhenotypeCompilerInputs};

    fn r86_germline() -> (PhenotypeCompilerInputs, CreatureGenome, InheritedNeuralWiring) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/standard-n2048-r86");
        let read = |file: &str| std::fs::read(root.join(file)).unwrap();
        (
            serde_json::from_slice(&read("compiler-inputs.json")).unwrap(),
            serde_json::from_slice(&read("donor-genome.json")).unwrap(),
            serde_json::from_slice(&read("inherited-wiring.json")).unwrap(),
        )
    }

    #[test]
    fn r86_batch_matches_individually_bound_founders() {
        let (inputs, donor, wiring) = r86_germline();
        assert!(inputs.genome().inherited_wiring.is_none());
        let foundation = inputs.n2048_candidate_asset().unwrap();
        let breeds = FoundingBreedPlan::RivalLineages;
        for population in [4, 8] {
            let mut config = CanonicalNewGameConfig::phase3(53047, population).unwrap();
            config.brain_class = BrainScaleTier::Standard2048;
            config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
            let game = create_canonical_new_game_with_n2048_germline_and_breeds(
                &config,
                &inputs,
                Some(&donor),
                Some(&wiring),
                breeds,
                false,
            )
            .unwrap();
            assert_eq!(game.receipt.founders.len(), usize::from(population));
            let registry = game.world.organism_registry();
            for (slot, receipt) in game.receipt.founders.iter().enumerate() {
                let record = registry.get(receipt.organism_id).unwrap();
                let meta = PreparedFounderSlot {
                    slot: slot as u16,
                    organism_id: OrganismId(slot as u64 + 1),
                    founder_seed: config.founder_seed_base * 16 + slot as u64 + 1,
                    world_label: receipt.world_label.clone(),
                    world_entity_id: receipt.world_entity_id,
                };
                // Give the sequential reference its own deep copy, as before batching.
                let private = Arc::new(wiring.clone());
                let origin = CheckpointBrain { source: inputs.genome(), donor: Some(&donor), wiring: Some(&private) };
                let (mut expected, mut creature) = build_single_founder_slot(
                    &meta,
                    &config,
                    donor.foundation,
                    foundation,
                    None,
                    FreshRecoveryResearch::None,
                    Some(origin),
                    true,
                    breeds,
                )
                .unwrap();
                if slot % 2 == 1 {
                    creature.appearance = creature.appearance.complement_founder(game.creatures[slot - 1].appearance);
                }
                expected.birth_appearance = Some(creature.appearance);
                assert!(serde_json::to_vec(&expected).unwrap() == serde_json::to_vec(record).unwrap(), "slot {slot}");
                assert_eq!(creature, game.creatures[slot]);
            }
        }
    }

    #[test]
    fn r86_batch_isolates_wiring_edits_and_rejects_invalid_edges() {
        let (inputs, donor, wiring) = r86_germline();
        let mut config = CanonicalNewGameConfig::phase3(53047, 4).unwrap();
        config.brain_class = BrainScaleTier::Standard2048;
        config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
        let create = |asset: &InheritedNeuralWiring| {
            create_canonical_new_game_with_n2048_germline_and_breeds(
                &config,
                &inputs,
                Some(&donor),
                Some(asset),
                FoundingBreedPlan::RivalLineages,
                false,
            )
        };
        let game = create(&wiring).unwrap();
        let registry = game.world.organism_registry();
        let first = registry.get(OrganismId(1)).unwrap().genome();
        let mut edited = first.clone();
        let asset = edited.brain.construction.inherited_wiring.as_mut().unwrap();
        Arc::make_mut(asset).vnext_sparse_edges[0].source = 2048;
        assert_eq!(create(asset).unwrap_err(), ScaffoldContractError::InvalidSparseProjectionSchema);
        for record in registry.iter() {
            let original = record.genome().brain.construction.inherited_wiring.as_ref().unwrap();
            assert_eq!(original.as_ref(), &wiring);
            assert!(!Arc::ptr_eq(asset, original));
            assert!(Arc::ptr_eq(first.brain.construction.inherited_wiring.as_ref().unwrap(), original));
        }
    }

    #[test]
    fn parallel_founder_staging_matches_sequential_slot_by_slot() {
        let mut config = CanonicalNewGameConfig::phase3(21419, 4).unwrap();
        config.brain_class = BrainScaleTier::Nano512;
        config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let game = create_canonical_new_game(&config, &foundation).unwrap();
        assert_eq!(game.creatures.len(), 4);
        assert_eq!(game.receipt.founders.len(), 4);
        assert_eq!(game.world.organism_registry().len(), 4);
        // Verify deterministic slot order and opposite-sex founder pairs.
        for (idx, creature) in game.creatures.iter().enumerate() {
            assert_eq!(creature.organism_id, OrganismId((idx + 1) as u64));
            assert_eq!(game.receipt.founders[idx].world_label, format!("founder-{:02}", idx + 1));
        }
        assert_ne!(game.creatures[0].appearance.sex(), game.creatures[1].appearance.sex());
        assert_ne!(game.creatures[2].appearance.sex(), game.creatures[3].appearance.sex());
        // Verify deterministic repeat matches bit-for-bit.
        let repeat = create_canonical_new_game(&config, &foundation).unwrap();
        assert_eq!(
            game.world.canonical_signature_digest().unwrap(),
            repeat.world.canonical_signature_digest().unwrap()
        );
        assert_eq!(game.creatures, repeat.creatures);
        assert_eq!(game.receipt, repeat.receipt);
    }

    #[test]
    fn parallel_founder_staging_early_error_preserves_contract_without_panic() {
        let mut config = CanonicalNewGameConfig::phase3(21419, 6).unwrap();
        config.brain_class = BrainScaleTier::Nano512;
        config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let manifest = foundation.manifest();
        let foundation_identity = FoundationGeneticIdentity::new(
            manifest.foundation_id().raw(),
            u16::try_from(manifest.foundation_version().raw()).unwrap(),
            manifest.compatibility_family_id().raw(),
            config.brain_class.default_class_id(),
        )
        .unwrap();
        let mut slots: Vec<PreparedFounderSlot> = (0..6u16)
            .map(|slot| {
                let ordinal = u64::from(slot) + 1;
                PreparedFounderSlot {
                    slot,
                    organism_id: OrganismId(ordinal),
                    founder_seed: config.founder_seed_base * 16 + ordinal,
                    world_label: format!("founder-{ordinal:02}"),
                    world_entity_id: WorldEntityId(ordinal),
                }
            })
            .collect();
        // Corrupt slot 2 (zero organism id) while leaving later slots valid so
        // parallel workers can hit earliest_err and skip trailing slots cleanly.
        slots[2].organism_id = OrganismId(0);
        let err = build_founder_slots(
            &slots,
            &config,
            foundation_identity,
            &foundation,
            None,
            FreshRecoveryResearch::None,
            None,
            false,
            FoundingBreedPlan::None,
        )
        .unwrap_err();
        assert_eq!(err, ScaffoldContractError::InvalidId);
    }
}
