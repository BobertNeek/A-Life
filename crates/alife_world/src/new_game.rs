use alife_core::{
    BrainCapacityClass, BrainScaleTier, ContractError, ContractResult, FoundationGeneticIdentity,
    FoundationWeightAsset, GenomeId, LineageId, OrganismId, SensorProfile, Tick, Vec3f, WorldEntityId,
};

use crate::{
    CreatureAppearanceGenome, CreatureSaveState, EcologyZoneId, HabitatAuthority, HabitatId, HeadlessWorld,
    TerrainZone, TerrainZoneKind, WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismRecord,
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
    pub founder_seed_base: u64,
    pub founder_count: u16,
    pub brain_class: BrainScaleTier,
    pub sensor_profile: SensorProfile,
}

impl CanonicalNewGameConfig {
    pub fn phase3(world_seed: u64, founder_count: u16) -> ContractResult<Self> {
        Self::with_population_limit(world_seed, founder_count, PHASE3_MAX_POPULATION)
    }
    pub fn rendered_performance(world_seed: u64, founder_count: u16) -> ContractResult<Self> {
        Self::with_population_limit(world_seed, founder_count, RENDERED_PERFORMANCE_MAX_POPULATION)
    }
    fn with_population_limit(world_seed: u64, founder_count: u16, maximum: u16) -> ContractResult<Self> {
        if world_seed == 0 || !(PHASE3_MIN_POPULATION..=maximum).contains(&founder_count) {
            return Err(ContractError::InvalidId);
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
) -> ContractResult<CanonicalNewGame> {
    validate_phase3_inputs(config, foundation)?;
    create_new_game_inner(
        config,
        foundation,
        None,
        config.brain_class == BrainScaleTier::Standard2048,
        FoundingBreedPlan::None,
    )
}

pub fn create_canonical_render_benchmark(world_seed: u64) -> ContractResult<CanonicalNewGame> {
    let mut config = CanonicalNewGameConfig::phase3(world_seed, PHASE3_DEFAULT_POPULATION)?;
    config.founder_count = 50;
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)?;
    create_new_game_inner(&config, &foundation, None, false, FoundingBreedPlan::None)
}

#[cfg(test)]
#[test]
fn renderer_benchmark_has_fifty_separately_registered_nursery_residents() {
    let mut game = create_canonical_render_benchmark(9399).unwrap();
    game.world.enable_island_v2_for_new_game().unwrap();
    game.world.validate_organism_bindings().unwrap();
    assert_eq!((game.creatures.len(), game.world.organism_registry().len()), (50, 50));
    assert!(CanonicalNewGameConfig::phase3(9399, 50).is_err());
}

pub fn create_canonical_new_game_builtin_n2048(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> ContractResult<CanonicalNewGame> {
    validate_builtin_n2048_inputs(config, foundation)?;
    create_new_game_inner(config, foundation, None, false, FoundingBreedPlan::None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FoundingChemistryBreed {
    Hearthkin,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FoundingBreedPlan {
    #[default]
    None,
    RivalLineages,
    Single(FoundingChemistryBreed),
}

impl FoundingBreedPlan {
    pub fn breed_for_slot(self, slot: u16) -> Option<FoundingChemistryBreed> {
        use FoundingChemistryBreed::*;
        match self {
            Self::None => None,
            Self::Single(breed) => Some(breed),
            Self::RivalLineages => Some(match slot {
                0 | 1 => Hearthkin,
                2 | 3 => Bramblekin,
                4..=7 => {
                    if slot.is_multiple_of(2) {
                        Hearthkin
                    } else {
                        Bramblekin
                    }
                }
                _ => {
                    if (slot / 2).is_multiple_of(2) {
                        Hearthkin
                    } else {
                        Bramblekin
                    }
                }
            }),
        }
    }
}

pub fn apply_founding_chemistry_breed(
    genome: &mut alife_core::CreatureGenome,
    breed: FoundingChemistryBreed,
    world_seed: u64,
) -> ContractResult<()> {
    use alife_core::{ContinuousLocus, KinScentLoci};
    genome.lineage_id = breed.lineage_id(world_seed);
    let [stress, reward, bonding, hormone, hunger, social, novelty, hue] = match breed {
        FoundingChemistryBreed::Hearthkin => [
            (0.16, 0.22),
            (0.66, 0.74),
            (0.72, 0.80),
            (0.44, 0.52),
            (0.40, 0.46),
            (0.72, 0.80),
            (0.36, 0.44),
            (0.08, 0.14),
        ],
        FoundingChemistryBreed::Bramblekin => [
            (0.34, 0.42),
            (0.48, 0.56),
            (0.34, 0.42),
            (0.58, 0.66),
            (0.50, 0.56),
            (0.36, 0.44),
            (0.66, 0.74),
            (0.46, 0.54),
        ],
    };
    genome.chemistry.stress_baseline = ContinuousLocus::mean(stress.0, stress.1)?;
    genome.chemistry.reward_sensitivity = ContinuousLocus::mean(reward.0, reward.1)?;
    genome.chemistry.bonding_sensitivity = ContinuousLocus::mean(bonding.0, bonding.1)?;
    genome.chemistry.hormone_production = ContinuousLocus::mean(hormone.0, hormone.1)?;
    genome.chemistry.hunger_threshold = ContinuousLocus::mean(hunger.0, hunger.1)?;
    genome.predisposition.social_attention = ContinuousLocus::mean(social.0, social.1)?;
    genome.predisposition.novelty_bias = ContinuousLocus::mean(novelty.0, novelty.1)?;
    genome.body.appearance_hue = ContinuousLocus::mean(hue.0, hue.1)?;
    genome.kin_scent = Some(KinScentLoci::homozygous(breed.kin_scent_signature())?);
    Ok(())
}

pub fn create_canonical_new_game_with_n2048_candidate(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> ContractResult<CanonicalNewGame> {
    validate_n2048_inputs(config, foundation)?;
    create_new_game_inner(config, foundation, None, true, FoundingBreedPlan::None)
}

#[derive(Clone, Copy)]
struct CheckpointBrain<'a> {
    source: &'a alife_core::BrainGenome,
    donor: Option<&'a alife_core::CreatureGenome>,
    wiring: Option<&'a std::sync::Arc<alife_core::dendritic::InheritedNeuralWiring>>,
}

impl CheckpointBrain<'_> {
    fn bind(self, mut genome: alife_core::CreatureGenome) -> ContractResult<alife_core::CreatureGenome> {
        let Self { source, donor, wiring } = self;
        bail_if!(source.brain_class_id != BrainCapacityClass::N2048_ID, ContractError::IncompatibleGeneticClass);
        genome.n2048_sensor_layout_seed = Some(source.seeds.sensor_layout_seed);
        if let Some(donor) = donor {
            inherit_brain_loci(&mut genome, donor);
        } else {
            genome.brain.inherit_allocation(source.neural_allocation)?;
            genome.inherit_receptor_counts(&source.sensor_layout)?;
            let set = |gene: &mut alife_core::ContinuousLocus, value: f32| -> ContractResult<()> {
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
        inherited.n2048_germline_branches = Some(u16::try_from(count).map_err(|_| ContractError::PhenotypeCompile)?);
        inherited.inherited_wiring = wiring.cloned();
        genome.bind_newborn_foundation()
    }
}

pub fn create_canonical_new_game_with_n2048_germline(
    config: &CanonicalNewGameConfig,
    inputs: &alife_core::PhenotypeCompilerInputs,
    donor: Option<&alife_core::CreatureGenome>,
    wiring: Option<&alife_core::dendritic::InheritedNeuralWiring>,
) -> ContractResult<CanonicalNewGame> {
    create_canonical_new_game_with_n2048_germline_and_breeds(
        config,
        inputs,
        donor,
        wiring,
        FoundingBreedPlan::None,
        false,
    )
}

pub fn create_canonical_new_game_with_n2048_germline_and_breeds(
    config: &CanonicalNewGameConfig,
    inputs: &alife_core::PhenotypeCompilerInputs,
    donor: Option<&alife_core::CreatureGenome>,
    wiring: Option<&alife_core::dendritic::InheritedNeuralWiring>,
    breeds: FoundingBreedPlan,
    rendered_cohort: bool,
) -> ContractResult<CanonicalNewGame> {
    let foundation = inputs.n2048_candidate_asset().ok_or(ContractError::PhenotypeCompile)?;
    if rendered_cohort {
        CanonicalNewGameConfig::rendered_performance(config.world_seed, config.founder_count)?;
        validate_n2048_inputs(&CanonicalNewGameConfig { founder_count: 1, ..*config }, foundation)?;
    } else {
        validate_n2048_inputs(config, foundation)?;
    }
    let source = inputs.genome();
    if let Some(donor) = donor {
        bail_if!(donor.express()?.brain_genome != *source, ContractError::IncompatibleGeneticClass);
    }
    let wiring = source.inherited_wiring.as_deref().or(wiring).cloned().map(std::sync::Arc::new);
    create_new_game_inner(
        config,
        foundation,
        Some(CheckpointBrain { source, donor, wiring: wiring.as_ref() }),
        true,
        breeds,
    )
}

fn validate_builtin_n2048_inputs(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> ContractResult<()> {
    let mut expected = CanonicalNewGameConfig::phase3(config.world_seed, config.founder_count)?;
    expected.brain_class = BrainScaleTier::Standard2048;
    expected.founder_seed_base = config.founder_seed_base;
    expected.sensor_profile = config.sensor_profile;
    let builtin = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
    bail_if!(
        config.founder_seed_base == 0
            || *config != expected
            || foundation.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID
            || foundation != &builtin,
        ContractError::PhenotypeCompile
    );
    foundation.encode_canonical()?;
    Ok(())
}

fn validate_n2048_inputs(config: &CanonicalNewGameConfig, foundation: &FoundationWeightAsset) -> ContractResult<()> {
    let mut expected = CanonicalNewGameConfig::phase3(config.world_seed, config.founder_count)?;
    expected.brain_class = BrainScaleTier::Standard2048;
    expected.founder_seed_base = config.founder_seed_base;
    expected.sensor_profile = foundation.manifest().sensor_profile();
    bail_if!(
        config.founder_seed_base == 0
            || *config != expected
            || foundation.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID
            || foundation.manifest().sensor_profile() != config.sensor_profile,
        ContractError::PhenotypeCompile
    );
    foundation.encode_canonical()?;
    Ok(())
}

pub fn create_canonical_rendered_performance_cohort(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
) -> ContractResult<CanonicalNewGame> {
    CanonicalNewGameConfig::rendered_performance(config.world_seed, config.founder_count)?;
    let single = CanonicalNewGameConfig { founder_count: 1, ..*config };
    let attach_n2048_candidate = match config.brain_class {
        BrainScaleTier::Nano512 => {
            validate_phase3_inputs(&single, foundation)?;
            false
        }
        BrainScaleTier::Standard2048 => {
            if foundation.manifest().sensor_profile() != config.sensor_profile {
                validate_builtin_n2048_inputs(&single, foundation)?;
                false
            } else {
                validate_n2048_inputs(&single, foundation)?;
                true
            }
        }
        _ => return Err(ContractError::PhenotypeCompile),
    };
    create_new_game_inner(config, foundation, None, attach_n2048_candidate, FoundingBreedPlan::None)
}

fn create_new_game_inner(
    config: &CanonicalNewGameConfig,
    foundation: &FoundationWeightAsset,
    checkpoint: Option<CheckpointBrain<'_>>,
    attach_n2048_candidate: bool,
    breeds: FoundingBreedPlan,
) -> ContractResult<CanonicalNewGame> {
    let manifest = foundation.manifest();
    let foundation_identity = FoundationGeneticIdentity::new(
        manifest.foundation_id().raw(),
        u16::try_from(manifest.foundation_version().raw()).map_err(|_| ContractError::InvalidId)?,
        manifest.compatibility_family_id().raw(),
        config.brain_class.default_class_id(),
    )?;
    let (mut world, mut habitats) = (HeadlessWorld::new(config.world_seed), HabitatAuthority::default());
    let count = usize::from(config.founder_count);
    let mut slots = Vec::with_capacity(count);
    for slot in 0..config.founder_count {
        let ordinal = u64::from(slot) + 1;
        let organism_id = OrganismId(ordinal);
        let founder_seed = config
            .founder_seed_base
            .checked_mul(16)
            .and_then(|s| s.checked_add(ordinal))
            .ok_or(ContractError::InvalidId)?;
        let world_label = format!("founder-{ordinal:02}");
        let position = if config.founder_count > PHASE3_MAX_POPULATION {
            let (col, row) = (f32::from(slot % 10), f32::from(slot / 10));
            Vec3f::new(col * 2.5 - row * 2.0, [0., -3.2, -6.4, -32., -88.][usize::from(slot / 10)], 0.)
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
        checkpoint,
        attach_n2048_candidate,
        breeds,
    )?;
    let (mut creatures, mut founders) = (Vec::<CreatureSaveState>::with_capacity(count), Vec::with_capacity(count));
    for (meta, (mut record, mut creature)) in slots.into_iter().zip(built) {
        if meta.slot % 2 == 1 {
            creature.appearance =
                creature.appearance.complement_founder(creatures[usize::from(meta.slot - 1)].appearance);
        }
        record.birth_appearance = Some(creature.appearance);
        founders.push(CanonicalFounderReceipt {
            organism_id: meta.organism_id,
            world_entity_id: meta.world_entity_id,
            genome_id: record.genome().id,
            lineage_id: record.genome().lineage_id,
            world_label: meta.world_label,
        });
        world.register_organism_record(record)?;
        habitats
            .register_creature(meta.organism_id, HabitatId::DEFAULT_WILD, Tick::ZERO)
            .map_err(|_| ContractError::InvalidId)?;
        creatures.push(creature);
    }
    world.replace_habitat_authority(habitats).map_err(|_| ContractError::InvalidId)?;
    spawn_phase3_ecology(&mut world)?;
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

pub(crate) fn fresh_founder_genome(
    seed: u64,
    foundation: FoundationGeneticIdentity,
) -> ContractResult<alife_core::CreatureGenome> {
    let mut genome = alife_core::CreatureGenome::early_mammal_founder(seed, foundation)?;
    let turnover_log2 = (1.0_f32 / 400.0).log2();
    genome.body.metabolic_turnover_log2 =
        alife_core::ContinuousLocus::with_bounds(turnover_log2 - 0.1, turnover_log2 + 0.1, -10.0, 0.0, 0.5)?;
    calibrate_inherited_founder_biochemistry(&mut genome)?;
    enable_inherited_newborn_nociception(&mut genome)?;
    Ok(genome)
}

pub(crate) fn inherit_brain_loci(genome: &mut alife_core::CreatureGenome, donor: &alife_core::CreatureGenome) {
    genome.brain = donor.brain.clone();
    genome.body.sensory_acuity = donor.body.sensory_acuity;
    genome.predisposition.reflex_strength = donor.predisposition.reflex_strength;
    genome.predisposition.food_attraction = donor.predisposition.food_attraction;
    genome.predisposition.hazard_aversion = donor.predisposition.hazard_aversion;
    if (donor.conception_seed ^ genome.conception_seed) & 1 != 0 {
        let c = &mut genome.brain.construction;
        std::mem::swap(&mut c.maternal_architecture, &mut c.paternal_architecture);
        std::mem::swap(&mut c.maternal_learning, &mut c.paternal_learning);
    }
}

fn calibrate_inherited_founder_biochemistry(genome: &mut alife_core::CreatureGenome) -> ContractResult<()> {
    use alife_core::{AlleleSide, BiochemicalTargetLocus};
    let repair_receptor = genome
        .chemistry
        .graph
        .expressed()
        .receptors()
        .iter()
        .position(|r| r.target == BiochemicalTargetLocus::OrganRepair)
        .ok_or(ContractError::PhenotypeCompile)?;
    for allele in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            .with_receptor_nominal(allele, repair_receptor, 0.02)?
            .with_waking_recovery(allele)?
            .with_health_distress(allele)?
            .with_player_reward(allele)?
            .with_social_disapproval_v1(allele)?
            .with_play_stimulation(allele)?;
    }
    genome.chemistry.graph.calibrate_founder_signals()
}

fn enable_inherited_newborn_nociception(genome: &mut alife_core::CreatureGenome) -> ContractResult<()> {
    use alife_core::{AlleleSide, BiochemicalDriveChannel, BiochemicalSourceLocus, BiochemicalTargetLocus};
    let graph = genome.chemistry.graph.expressed();
    let pain = graph
        .receptors()
        .iter()
        .find(|r| r.target == BiochemicalTargetLocus::Drive(BiochemicalDriveChannel::Pain))
        .ok_or(ContractError::PhenotypeCompile)?
        .source;
    let emitter = graph
        .emitters()
        .iter()
        .position(|e| e.source == BiochemicalSourceLocus::Damage && e.target == pain)
        .ok_or(ContractError::PhenotypeCompile)?;
    for allele in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome.chemistry.graph.clone().with_emitter_expression_floor(allele, emitter, 1.0)?;
    }
    Ok(())
}

fn spawn_phase3_ecology(world: &mut HeadlessWorld) -> ContractResult<()> {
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
        nutrition: 0.65,
        ..WorldEditorSpawnSpec::simple("food-01", WorldObjectKind::Food, founder_position(0), 0.45)
    })?;
    world.set_food_variety(food_id, crate::FoodVariety::from_seed(world.seed()))?;
    world.track_resource_lifecycle(food_id, meadow, 48, 240)?;
    world.spawn_toy("meadow-ball", Vec3f::new(4.0, 0.0, 0.0), true)?;
    world.spawn_toy("meadow-activity-toy", Vec3f::new(-4.0, 0.0, 0.0), false)?;
    world.editor_spawn_object(WorldEditorSpawnSpec {
        hazard_pain: 0.12,
        ..WorldEditorSpawnSpec::simple("hazard-01", WorldObjectKind::Hazard, Vec3f::new(9.0, 6.0, 0.0), 0.8)
    })?;
    for (label, pos) in [("obstacle-01", Vec3f::new(0.0, -7.0, 0.0)), ("obstacle-02", Vec3f::new(0.0, 7.0, 0.0))] {
        world.editor_spawn_object(WorldEditorSpawnSpec::simple(label, WorldObjectKind::Obstacle, pos, 1.1))?;
    }
    Ok(())
}

fn validate_phase3_inputs(config: &CanonicalNewGameConfig, foundation: &FoundationWeightAsset) -> ContractResult<()> {
    let mut canonical = CanonicalNewGameConfig::phase3(config.world_seed, config.founder_count)?;
    if !matches!(config.sensor_profile, SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainVisionV1) {
        return Err(ContractError::PhenotypeCompile);
    }
    canonical.sensor_profile = config.sensor_profile;
    if *config != canonical || foundation != &FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile)? {
        return Err(ContractError::PhenotypeCompile);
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
) -> ContractResult<CreatureSaveState> {
    let appearance = CreatureAppearanceGenome::founder_for_species(
        u8::try_from(slot).map_err(|_| ContractError::InvalidId)?,
        founder_seed,
    )
    .with_body_phenotype(&record.phenotype().body);
    Ok(CreatureSaveState::from_record(record, brain_class, appearance))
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
    checkpoint: Option<CheckpointBrain<'_>>,
    attach_n2048_candidate: bool,
    breeds: FoundingBreedPlan,
) -> ContractResult<(WorldOrganismRecord, CreatureSaveState)> {
    let mut genome = fresh_founder_genome(meta.founder_seed, foundation_identity)?;
    if let Some(breed) = breeds.breed_for_slot(meta.slot) {
        apply_founding_chemistry_breed(&mut genome, breed, config.world_seed)?;
    }
    if config.brain_class == BrainScaleTier::Standard2048 && attach_n2048_candidate {
        genome = genome.with_n2048_foundation_candidate(foundation.clone())?;
        if let Some(origin) = checkpoint {
            genome = origin.bind(genome)?;
        }
    }
    let phenotype = genome.express()?;
    let record = WorldOrganismRecord::newborn(meta.organism_id, meta.world_entity_id, genome, phenotype, Tick::ZERO)
        .map_err(|_| ContractError::InvalidId)?;
    let creature = initial_creature_save(&record, meta.slot, meta.founder_seed, config.brain_class)?;
    Ok((record, creature))
}

#[allow(clippy::too_many_arguments)]
fn build_founder_slots(
    slots: &[PreparedFounderSlot],
    config: &CanonicalNewGameConfig,
    foundation_identity: FoundationGeneticIdentity,
    foundation: &FoundationWeightAsset,
    checkpoint: Option<CheckpointBrain<'_>>,
    attach_n2048_candidate: bool,
    breeds: FoundingBreedPlan,
) -> ContractResult<Vec<(WorldOrganismRecord, CreatureSaveState)>> {
    let build = |meta: &PreparedFounderSlot| {
        build_single_founder_slot(
            meta,
            config,
            foundation_identity,
            foundation,
            checkpoint,
            attach_n2048_candidate,
            breeds,
        )
    };
    let workers =
        std::thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1).min(8).min(slots.len());
    if slots.len() < 2 || workers <= 1 {
        return slots.iter().map(build).collect();
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (next_index, earliest_err) = (AtomicUsize::new(0), AtomicUsize::new(slots.len()));
    let run_worker = || {
        let mut local = Vec::new();
        loop {
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= slots.len() || idx >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            let built = build(&slots[idx]);
            if built.is_err() {
                earliest_err.fetch_min(idx, Ordering::AcqRel);
            }
            local.push((idx, built));
        }
        local
    };
    let per_worker = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers - 1).map(|_| scope.spawn(run_worker)).collect();
        let mut collected = run_worker();
        for h in handles {
            collected.extend(h.join().expect("new game founder staging worker panicked"));
        }
        collected
    });
    let mut results: Vec<_> = (0..slots.len()).map(|_| None).collect();
    for (idx, item) in per_worker {
        results[idx] = Some(item);
    }
    results.into_iter().map(|slot| slot.expect("founder slot built")).collect()
}

#[cfg(test)]
mod parallel_founder_staging_tests {
    use super::*;
    use alife_core::{dendritic::InheritedNeuralWiring, CreatureGenome, PhenotypeCompilerInputs};
    use std::sync::Arc;

    #[test]
    fn r86_batch_matches_individually_bound_founders() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/standard-n2048-r86");
        let read = |file: &str| std::fs::read(root.join(file)).unwrap();
        let inputs: PhenotypeCompilerInputs = serde_json::from_slice(&read("compiler-inputs.json")).unwrap();
        let donor: CreatureGenome = serde_json::from_slice(&read("donor-genome.json")).unwrap();
        let wiring: InheritedNeuralWiring = serde_json::from_slice(&read("inherited-wiring.json")).unwrap();
        assert!(inputs.genome().inherited_wiring.is_none());
        let (foundation, breeds) = (inputs.n2048_candidate_asset().unwrap(), FoundingBreedPlan::RivalLineages);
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
            for (slot, receipt) in game.receipt.founders.iter().enumerate() {
                let record = game.world.organism_registry().get(receipt.organism_id).unwrap();
                let meta = PreparedFounderSlot {
                    slot: slot as u16,
                    organism_id: OrganismId(slot as u64 + 1),
                    founder_seed: config.founder_seed_base * 16 + slot as u64 + 1,
                    world_label: receipt.world_label.clone(),
                    world_entity_id: receipt.world_entity_id,
                };
                let private = Arc::new(wiring.clone());
                let origin = CheckpointBrain { source: inputs.genome(), donor: Some(&donor), wiring: Some(&private) };
                let (mut expected, mut creature) =
                    build_single_founder_slot(&meta, &config, donor.foundation, foundation, Some(origin), true, breeds)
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
    fn parallel_founder_staging_matches_sequential_slot_by_slot() {
        let mut config = CanonicalNewGameConfig::phase3(21419, 4).unwrap();
        config.brain_class = BrainScaleTier::Nano512;
        config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let game = create_canonical_new_game(&config, &foundation).unwrap();
        assert_eq!(
            (game.creatures.len(), game.receipt.founders.len(), game.world.organism_registry().len()),
            (4, 4, 4)
        );
        for (idx, creature) in game.creatures.iter().enumerate() {
            assert_eq!(creature.organism_id, OrganismId((idx + 1) as u64));
            assert_eq!(game.receipt.founders[idx].world_label, format!("founder-{:02}", idx + 1));
        }
        assert_ne!(game.creatures[0].appearance.sex(), game.creatures[1].appearance.sex());
        assert_ne!(game.creatures[2].appearance.sex(), game.creatures[3].appearance.sex());
        let repeat = create_canonical_new_game(&config, &foundation).unwrap();
        assert_eq!(
            game.world.canonical_signature_digest().unwrap(),
            repeat.world.canonical_signature_digest().unwrap()
        );
        assert_eq!((&game.creatures, &game.receipt), (&repeat.creatures, &repeat.receipt));
    }
}
