//! Single-locus diagnostics on an immutable trained founder. These are
//! mechanism checks. No selection, breeding population or training run.
use super::*;
use alife_core::{
    BrainCapacityClass, BrainPhenotype, ContinuousLocus, CreatureGenome, DecoderHeadKind, DecoderLifetimeRatePolicyV1,
    MemoryBankConfig, OrganismId, PhenotypeCompiler, Tick,
};
use alife_gpu_backend::{GpuDevelopmentalPlasticity, GpuV11CausalState};
use alife_runtime::canonical_preparation::{
    attention_selection_policy_for, foundation_construction_development, predictor_for_phenotype,
    sleep_consolidation_config_for,
};
use serde_json::{json, Value};

#[cfg(feature = "gpu-tests")]
mod hardware;

type ResultOf<T> = Result<T, Box<dyn std::error::Error>>;

struct Fixture {
    game: CanonicalNewGame,
    source: LoadedCheckpointGermline,
}
impl Fixture {
    fn load() -> ResultOf<Self> {
        let mut cfg = GenerationalSurvivorConfig::new(std::env::var("ALIFE_EXPRESSION_CHECKPOINT")?.into());
        cfg.founders = 2;
        cfg.mutations_disabled = true;
        cfg.seed = 21419;
        cfg.habitat = GenerationalHabitat::Island;
        let source = load_checkpoint_germline(&cfg.checkpoint_path)?;
        let game = build_cohort_world(&cfg, &source)?;
        Ok(Self { game, source })
    }

    fn founder(&self, id: u64) -> &CreatureGenome {
        self.game.world.organism_registry().get(OrganismId(id)).unwrap().genome()
    }

    fn construct(&self, genome: CreatureGenome) -> ResultOf<Newborn> {
        let genome = genome.bind_newborn_foundation()?;
        let expressed = genome.express()?;
        let development = expressed.development_state_at(Tick::ZERO)?;
        let construction =
            foundation_construction_development(&expressed.brain_genome, &BrainCapacityClass::n2048(), &development)?;
        let asset = genome.n2048_foundation_candidate.clone().unwrap();
        let reference = self.source.compiler_inputs.n2048_candidate_asset().unwrap();
        assert_eq!(asset.weights().len(), reference.weights().len());
        assert!(asset.weights().iter().zip(reference.weights()).all(|(a, b)| a.to_bits() == b.to_bits()));
        let (brain, inputs) =
            PhenotypeCompiler::compile_n2048_foundation_candidate(expressed.brain_genome.clone(), construction, asset)?;
        let wiring = genome.brain.construction.inherited_wiring.as_deref().ok_or("missing V11 germline")?;
        assert!(brain.cognitive_architecture().inherited_wiring() == Some(wiring));
        let state = GpuV11CausalState::for_phenotype(&brain)?;
        let upload = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&brain, state.checkpoint())?;
        assert_eq!(upload.v11_checkpoint, GpuV11CausalState::restore(state.checkpoint())?.checkpoint());
        Ok(Newborn { genome, inputs, expressed, brain, state, upload })
    }
}

struct Newborn {
    genome: CreatureGenome,
    inputs: PhenotypeCompilerInputs,
    expressed: CreaturePhenotype,
    brain: BrainPhenotype,
    state: GpuV11CausalState,
    upload: GpuLiveTopologyCheckpointV1,
}

fn interventions() -> Vec<(&'static str, Value)> {
    vec![
        ("reflex_strength", json!(0.0)),
        ("food_attraction", json!(0.0)),
        ("hazard_aversion", json!(0.0)),
        ("sensory_lobe_ratio", json!(1.0)),
        ("association_lobe_ratio", json!(1.0)),
        ("working_memory_ratio", json!(1.0)),
        ("connectivity_density", json!(1.0)),
        ("plasticity", json!(0.0)),
        ("receptor_sensitivity", json!(1.0)),
        ("genetic_weight_variation", json!(1.0)),
        ("attention_capacity", json!(4)),
        ("active_concept_limit", json!(2)),
        ("active_gap_limit", json!(1)),
        ("predictor_capacity", json!(32)),
        ("motor_head_count", json!(4)),
        ("motor_head_width", json!(48)),
        ("dendritic_branch_capacity", json!(768)),
        ("structural_candidate_budget", json!(128)),
        ("structural_edit_budget", json!(4)),
        ("predictor_learning_rate", json!(0.1)),
        ("sleep_trigger_threshold", json!(0.3)),
        ("sleep_replay_rate", json!(0.5)),
        ("sleep_consolidation_rate", json!(0.2)),
        ("attention_learning_rate", json!(0.03)),
        ("concept_learning_rate", json!(0.03)),
        ("motor_learning_rate", json!(0.03)),
        ("structural_learning_rate", json!(0.03)),
        ("learning.eligibility_decay", json!(0.7)),
        ("learning.base_learning_rate", json!(0.02)),
        ("learning.normalization_rate", json!(0.005)),
        ("learning.sleep_replay_rate", json!(0.15)),
        ("learning.fast_min", json!(-1.0)),
        ("learning.fast_max", json!(1.0)),
        ("learning.sleep_staging_rate", json!(0.2)),
        ("learning.sleep_weight_limit", json!(2.0)),
        ("learning.sleep_fast_decay_rate", json!(0.3)),
        ("receptor.0", json!(1.5)),
        ("receptor.1", json!(1.5)),
        ("receptor.2", json!(1.5)),
        ("receptor.3", json!(1.5)),
        ("receptor.4", json!(1.5)),
        ("receptor.5", json!(1.5)),
        ("receptor.6", json!(1.5)),
        ("receptor.7", json!(1.5)),
        ("memory_candidate_bound", json!(0.125)),
        ("episodic_capacity", json!(512)),
        ("procedural_distance_gain", json!(3.0)),
        ("motor_layout_v2", json!(2)),
        ("motor_layout_v3", json!(3)),
        ("grip_proprioception", json!(true)),
        ("action_candidate_credit_profile", json!("SignedConsequences")),
        ("decoder_lifetime_rate_policy", json!(0.5)),
    ]
}

fn intervene(mut genome: CreatureGenome, name: &str, value: &Value) -> ResultOf<CreatureGenome> {
    let genes = &mut genome.brain;
    let allele = || {
        let v = value.as_f64().unwrap() as f32;
        ContinuousLocus::mean(v, v)
    };
    let c = &mut genes.construction;
    let mut architecture = c.maternal_architecture;
    let mut learning = c.maternal_learning;
    match name {
        "reflex_strength" => genome.predisposition.reflex_strength = allele()?,
        "food_attraction" => genome.predisposition.food_attraction = allele()?,
        "hazard_aversion" => genome.predisposition.hazard_aversion = allele()?,
        "sensory_lobe_ratio" => genes.sensory_lobe_ratio = allele()?,
        "association_lobe_ratio" => genes.association_lobe_ratio = allele()?,
        "working_memory_ratio" => genes.working_memory_ratio = allele()?,
        "connectivity_density" => genes.connectivity_density = allele()?,
        "plasticity" => genes.plasticity = allele()?,
        "receptor_sensitivity" => genes.receptor_sensitivity = allele()?,
        "genetic_weight_variation" => genes.genetic_weight_variation = allele()?,
        "episodic_capacity" => c.set_episodic_capacity(value.as_u64().unwrap() as u32)?,
        "procedural_distance_gain" => {
            c.maternal_distance_gain = value.as_f64().unwrap() as f32;
            c.paternal_distance_gain = c.maternal_distance_gain;
        }
        "memory_candidate_bound" => {
            architecture = architecture.with_memory_candidate_bound_v4(value.as_f64().unwrap() as f32)?
        }
        "motor_layout_v2" => architecture = architecture.with_independent_orientation_v2(2)?,
        "motor_layout_v3" => architecture = architecture.with_grounded_orientation_v3(2)?,
        "grip_proprioception" => architecture = architecture.with_grip_proprioception_v5()?,
        "action_candidate_credit_profile" => {
            learning = learning.with_action_candidate_credit_profile(
                alife_core::genome::ActionCandidateCreditProfileV1::SignedConsequences,
            )?
        }
        "decoder_lifetime_rate_policy" => {
            learning = learning.with_decoder_lifetime_rate_policy(Some(
                DecoderLifetimeRatePolicyV1::default()
                    .with_head_scale(DecoderHeadKind::ActionCandidate, value.as_f64().unwrap() as f32)?,
            ))?
        }
        _ if name.starts_with("learning.") || name.starts_with("receptor.") => {
            let mut wire = serde_json::to_value(learning)?;
            if let Some(lane) = name.strip_prefix("receptor.") {
                wire["receptor_profile"][lane.parse::<usize>()?] = value.clone();
            } else {
                *wire.get_mut(name.strip_prefix("learning.").unwrap()).unwrap() = value.clone();
            }
            learning = serde_json::from_value(wire)?;
        }
        _ => {
            let mut wire = serde_json::to_value(architecture)?;
            *wire.get_mut(name).unwrap() = value.clone();
            architecture = serde_json::from_value(wire)?;
        }
    }
    c.maternal_architecture = architecture;
    c.paternal_architecture = architecture;
    c.maternal_learning = learning;
    c.paternal_learning = learning;
    Ok(genome)
}

fn report(name: &str, value: &Value) -> ResultOf<()> {
    if let Some(folder) = std::env::var_os("ALIFE_EXPRESSION_REPORT") {
        fs::write(PathBuf::from(folder).join(name), serde_json::to_vec_pretty(value)?)?;
    }
    Ok(())
}

impl Newborn {
    /// Re-import through the production registry so world-side perception
    /// sees the same inherited design as the compiled brain under test.
    fn world(&self, with_donor: bool) -> ResultOf<HeadlessWorld> {
        Ok(self.game(with_donor)?.world)
    }

    fn game(&self, with_donor: bool) -> ResultOf<CanonicalNewGame> {
        let mut config = CanonicalNewGameConfig::phase3(21419, 2)?;
        config.brain_class = BrainScaleTier::Standard2048;
        config.sensor_profile = self.brain.sensor_profile();
        let mut game = create_canonical_new_game_with_n2048_germline(
            &config,
            &self.inputs,
            with_donor.then_some(&self.genome),
            None,
        )?;
        let world = &mut game.world;
        world.enable_island_v2_for_new_game()?;
        world.disable_island_offspring_mutations()?;
        let record = world.organism_registry().get(OrganismId(1)).unwrap();
        let actual = &record.phenotype().brain_genome;
        let expected = self.inputs.genome();
        assert_eq!(actual.innate_priority, expected.innate_priority);
        assert_eq!(actual.sensor_layout, expected.sensor_layout);
        assert_eq!(actual.cognitive_architecture(), expected.cognitive_architecture());
        assert_eq!(actual.inherited_wiring, expected.inherited_wiring);
        assert_eq!(actual.neural_allocation, expected.neural_allocation);
        assert_eq!(actual.plasticity_parameters(), expected.plasticity_parameters());
        assert_eq!(actual.plasticity_mask, expected.plasticity_mask);
        if with_donor {
            assert_eq!(actual, expected);
        }
        Ok(game)
    }

    fn object_repertoire(&self) -> ResultOf<Value> {
        let mut world = self.world(true)?;
        let id = OrganismId(1);
        let body = world.organism_registry().get(id).unwrap().biochemistry().homeostasis;
        let draft = world.perception_frame_draft(id, world.tick(), SensorProfile::GroundedObjectSlotsV1, body)?;
        let orientation = draft.candidates().iter().any(|c| c.action_id == HeadlessActionIds::LOOK_LEFT);
        let grip = draft.grip_proprioception().map(|r| r.inspected_objects());
        if let Some(count) = grip {
            assert!(count > 0);
        }
        Ok(json!({"look_left":orientation,"grip_scan":grip}))
    }

    fn measure(&self, name: &str) -> ResultOf<Value> {
        let b = &self.brain;
        let plan = b.cognitive_architecture();
        let mut rates = GpuDevelopmentalPlasticity::default();
        rates.update(
            b,
            &self.expressed.development_state_at(Tick::ZERO)?,
            self.expressed.brain_genome.plasticity_parameters(),
        )?;
        let layers = |lane| {
            b.projections().iter().map(|p| rates.effective_rate(0.001, Some(p.route_index()), lane)).collect::<Vec<_>>()
        };
        let receptors = b.plasticity_receptors();
        Ok(match name {
            "reflex_strength" | "food_attraction" | "hazard_aversion" => {
                use alife_core::{CandidateActionFamily, CandidateFeatureVector, DriveSnapshot};
                let mut drives = DriveSnapshot::baseline();
                let mut features = CandidateFeatureVector::zero();
                features.0[1] = 1.0;
                features.0[18] = 1.0;
                let family = match name {
                    "food_attraction" => {
                        drives.hunger = 0.98;
                        features.0[15] = 0.8;
                        CandidateActionFamily::Ingest
                    }
                    "hazard_aversion" => {
                        drives.pain = 0.98;
                        features.0[15] = -0.8;
                        CandidateActionFamily::Avoid
                    }
                    _ => {
                        drives.fatigue = 0.98;
                        CandidateActionFamily::Rest
                    }
                };
                let row = b
                    .candidate_decoder()
                    .families()
                    .iter()
                    .find(|d| d.family() == family)
                    .ok_or("missing survival decoder")?;
                json!(row.innate_contribution(drives, features))
            }
            "sensory_lobe_ratio"
            | "association_lobe_ratio"
            | "working_memory_ratio"
            | "connectivity_density"
            | "motor_head_width" => json!(self.state.vnext_sparse_edges().len()),
            "plasticity" => json!(b
                .synapses()
                .iter()
                .filter(|s| matches!(s.kind(), alife_core::CompiledSynapseKind::Recurrent)
                    && receptors[s.receptor_index() as usize].is_delta_enabled())
                .count()),
            "receptor_sensitivity" => json!(b.sensor_encoder().assignments().len()),
            "procedural_distance_gain" => json!(self.expressed.brain_genome.procedural_distance_gain),
            "genetic_weight_variation" => json!(self.expressed.brain_genome.genetic_prior_seed.to_string()),
            "attention_capacity" => json!(attention_selection_policy_for(b).requested_focal_count),
            "active_concept_limit" => json!(plan.active_concept_limit()),
            "active_gap_limit" => json!(plan.active_gap_limit()),
            "predictor_capacity" => json!(predictor_for_phenotype(b)?.extra_components()),
            "motor_head_count" | "motor_layout_v2" => {
                json!(format!("{:?}", b.candidate_decoder().factorized_motor_channels(b)?))
            }
            "motor_layout_v3" | "grip_proprioception" => self.object_repertoire()?,
            "dendritic_branch_capacity" => json!(self.state.dendritic_branches().branches().len()),
            "structural_candidate_budget" => json!(plan.structural_candidate_budget()),
            "structural_edit_budget" => json!(plan.structural_edit_budget()),
            "predictor_learning_rate" => json!(plan.predictor_learning_rate()),
            "sleep_trigger_threshold" => {
                let config = sleep_consolidation_config_for(b)?;
                let mut homeostasis = alife_core::HomeostaticSnapshot::baseline(Tick(1));
                homeostasis.hormones.sleep_pressure = 0.45;
                let triggers = alife_core::SleepController::new(config)?
                    .evaluate_homeostasis(&homeostasis, alife_core::HomeostaticParameters::reference(), Tick(1))?
                    .is_some();
                assert_eq!(triggers, config.sleep_pressure_threshold.raw() <= 0.45);
                json!({"threshold":config.sleep_pressure_threshold.raw(),"enters_sleep_at_045":triggers})
            }
            "sleep_replay_rate" => json!(layers(2)),
            "sleep_consolidation_rate" | "learning.sleep_staging_rate" => json!(b.effective_sleep_staging_rate()),
            "attention_learning_rate" | "concept_learning_rate" | "motor_learning_rate" => json!(layers(1)),
            "structural_learning_rate" => json!(plan.structural_learning_gain()),
            "memory_candidate_bound" => json!(b.candidate_decoder().memory_channel().unwrap().max_candidate_gain()),
            "action_candidate_credit_profile" | "decoder_lifetime_rate_policy" => {
                let credit = name == "action_candidate_credit_profile";
                let target = if credit { DecoderHeadKind::MemoryContext } else { DecoderHeadKind::ActionCandidate };
                let mut assigned = b.synapses().iter().filter_map(|s| {
                    if matches!(s.kind(),alife_core::CompiledSynapseKind::Decoder(coord) if coord.head()==target) {
                        let r = &receptors[s.receptor_index() as usize];
                        return Some(if credit { r.receptor_profile().weights()[0] } else { r.learning_rate() });
                    }
                    None
                });
                json!(assigned.by_ref().max_by(f32::total_cmp).ok_or("missing decoder connections")?)
            }
            "episodic_capacity" => json!(MemoryBankConfig::for_newborn(b)?.capacity),
            "learning.sleep_weight_limit" => json!(b.sleep_consolidation_plan().weight_limit()),
            "learning.sleep_fast_decay_rate" => json!(b.sleep_consolidation_plan().fast_decay_rate()),
            _ => {
                let mut values = Vec::new();
                for r in receptors.iter().filter(|r| r.is_delta_enabled()) {
                    let v = match name {
                        "learning.eligibility_decay" => r.eligibility_decay(),
                        "learning.base_learning_rate" => r.learning_rate(),
                        "learning.normalization_rate" => r.normalization_rate(),
                        "learning.sleep_replay_rate" => r.sleep_replay_rate(),
                        "learning.fast_min" => r.fast_weight_bounds().0,
                        "learning.fast_max" => r.fast_weight_bounds().1,
                        _ => {
                            let lane = name.strip_prefix("receptor.").unwrap().parse::<usize>()?;
                            let mut lanes = [0.; 8];
                            lanes[lane] = 1.;
                            r.receptor_profile().project(&alife_core::NeuromodulatoryFrame::try_new(lanes)?)?
                        }
                    };
                    values.push(json!(v));
                }
                json!(values)
            }
        })
    }
}

#[test]
#[ignore = "requires ALIFE_EXPRESSION_CHECKPOINT pointing to R83"]
fn r83_birth_expression() -> ResultOf<()> {
    let fixture = Fixture::load()?;
    let original = fixture.construct(fixture.founder(1).clone())?;
    assert!(fixture.source.donor.is_some(), "R83 should retain both homologs");
    let reference = fixture.source.germline_v11.as_ref().unwrap();
    assert!(original.brain.cognitive_architecture().inherited_wiring() == Some(reference));
    assert_eq!(original.state.dendritic_branches(), &reference.dendritic_branches);
    assert_eq!(original.state.vnext_sparse_edges(), reference.vnext_sparse_edges);
    let mut observations = BTreeMap::new();
    for (name, value) in interventions() {
        eprintln!("checking {name}");
        let genome = intervene(fixture.founder(1).clone(), name, &value)?;
        let variant = fixture.construct(genome)?;
        assert_eq!(original.upload.genetic_weight_bits, variant.upload.genetic_weight_bits);
        assert_eq!(original.upload.source_indices, variant.upload.source_indices);
        if matches!(
            name,
            "reflex_strength"
                | "food_attraction"
                | "hazard_aversion"
                | "plasticity"
                | "motor_layout_v3"
                | "connectivity_density"
                | "receptor_sensitivity"
                | "episodic_capacity"
        ) {
            variant.world(false)?;
        }
        let before = original.measure(name)?;
        let after = variant.measure(name)?;
        assert_ne!(before, after, "{name}");
        observations.insert(name, json!({"allele":value,"before":before,"after":after}));
    }
    let small = fixture.construct(intervene(fixture.founder(1).clone(), "episodic_capacity", &json!(4))?)?;
    assert_eq!(sleep_consolidation_config_for(&small.brain)?.memory_max_records_after, 4);
    // At the extremes every region, the density and every motor head
    // compete for one finite sparse projection buffer. Width and number
    // of heads must remain jointly viable for every supported layout.
    let mut extremes = Vec::new();
    for count in 1..=5 {
        for high in [false, true] {
            let mut genome = fixture.founder(1).clone();
            if count == 5 {
                genome = intervene(genome, "motor_layout_v3", &json!(3))?;
            }
            for name in ["sensory_lobe_ratio", "association_lobe_ratio", "working_memory_ratio", "connectivity_density"]
            {
                genome = intervene(genome, name, &json!(if high { 1. } else { 0. }))?;
            }
            for (name, value) in [
                ("dendritic_branch_capacity", json!(4096)),
                ("motor_head_count", json!(count)),
                ("motor_head_width", json!(if high { 224 } else { 1 })),
                ("predictor_capacity", json!(32)),
            ] {
                genome = intervene(genome, name, &value)?;
            }
            let born = fixture.construct(genome).map_err(|e| format!("heads={count} high={high}: {e}"))?;
            assert_eq!(born.state.dendritic_branches().branches().len(), 4096);
            assert_eq!(born.brain.cognitive_architecture().motor_head_count(), count);
            let edges = born.state.vnext_sparse_edges();
            assert!(edges.len() <= alife_core::MAX_VNEXT_SPARSE_EDGES);
            // The upload sorts new and inherited edges together by target,
            // source and route. Check every original, including duplicates.
            let mut remaining = edges.iter();
            for prior in &reference.vnext_sparse_edges {
                assert!(
                    remaining.any(|e| e == prior && e.weight.to_bits() == prior.weight.to_bits()),
                    "lost inherited edge {prior:?}"
                );
            }
            let disabled =
                born.upload.synapse_learning_metadata_words.as_chunks::<8>().0.iter().filter(|r| r[7] != 0).count();
            assert_eq!(disabled > 192, !high);
            assert_eq!(original.upload.genetic_weight_bits, born.upload.genetic_weight_bits);
            assert_eq!(original.upload.source_indices, born.upload.source_indices);
            let plan = born.brain.cognitive_architecture();
            let width = if high { 224 / u16::from(count) } else { 1 };
            assert_eq!(plan.motor_head_width(), width);
            let row = json!({"heads":count, "high":high, "width":width, "sparse_edges":edges.len(),
                "withdrawn":disabled, "branches":born.state.dendritic_branches().branches().len(),
                "allocation":plan.allocation()});
            eprintln!("combined {row}");
            extremes.push(row);
        }
    }
    // Reproduce through the actual checkpoint crossing path, including a
    // below-floor request, then reconstruct a fresh child from serialized DNA.
    let mut parents = [fixture.founder(1).clone(), fixture.founder(2).clone()];
    for parent in &mut parents {
        for (name, value) in [
            ("sensory_lobe_ratio", json!(1.0)),
            ("motor_head_count", json!(4)),
            ("motor_head_width", json!(224)),
            ("dendritic_branch_capacity", json!(1)),
            ("episodic_capacity", json!(512)),
        ] {
            *parent = intervene(parent.clone(), name, &value)?;
        }
    }
    let child = CreatureGenome::reproduce_with_mutation(&parents[0], &parents[1], 20261221, false)?;
    assert!(child.provenance.mutations.is_empty());
    let genome: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&child)?)?;
    assert_eq!(genome, child);
    let restored = fixture.construct(genome)?;
    assert_eq!(restored.state.dendritic_branches(), &reference.dendritic_branches);
    assert_eq!(restored.brain.cognitive_architecture().motor_head_width(), 56);
    assert_eq!(restored.brain.cognitive_architecture().allocation().sensory, 16);
    assert_eq!(MemoryBankConfig::for_newborn(&restored.brain)?.capacity, 512);
    // These are construction checks only. Include ordinary mutations and
    // deliberately force crossovers between dissimilar layout policies.
    let mut crosses = Vec::new();
    for mixed in [false, true] {
        let mut a = fixture.founder(1).clone();
        let mut b = fixture.founder(2).clone();
        if mixed {
            for (name, value) in [
                ("motor_layout_v3", json!(3)),
                ("grip_proprioception", json!(true)),
                ("memory_candidate_bound", json!(0.125)),
                ("episodic_capacity", json!(512)),
                ("association_lobe_ratio", json!(0.)),
                ("dendritic_branch_capacity", json!(1)),
            ] {
                a = intervene(a, name, &value)?;
            }
            b = intervene(b, "motor_head_width", &json!(224))?;
            for parent in [&mut a, &mut b] {
                parent.reproduction.crossover_probability = ContinuousLocus::mean(1., 1.)?;
            }
        }
        for seed in 21419..21435 {
            let child = CreatureGenome::reproduce(&a, &b, seed)
                .map_err(|e| format!("cross mixed={mixed} seed={seed} failed before admission: {e}"))?;
            let changed = child
                .provenance
                .mutations
                .iter()
                .filter_map(|m| match m {
                    alife_core::MutationRecord::Continuous {
                        chromosome: alife_core::ChromosomeKind::Brain,
                        locus_index,
                        ..
                    } => Some(*locus_index),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let restored: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&child)?)?;
            assert_eq!(child, restored);
            let newborn = fixture
                .construct(restored)
                .map_err(|e| format!("cross mixed={mixed} seed={seed} failed on admission: {e}"))?;
            let plan = newborn.brain.cognitive_architecture();
            assert!(
                newborn.state.dendritic_branches().branches().len() >= reference.dendritic_branches.branches().len()
            );
            assert_eq!(original.upload.genetic_weight_bits, newborn.upload.genetic_weight_bits);
            assert_eq!(original.upload.source_indices, newborn.upload.source_indices);
            assert!(u16::from(plan.motor_head_count()) * plan.motor_head_width() <= 224);
            crosses.push(json!({"seed":seed,"mixed":mixed,"brain_loci":changed,
                "branches":newborn.state.dendritic_branches().branches().len(),"allocation":plan.allocation()}));
        }
    }
    assert!(crosses.iter().any(|r| !r["brain_loci"].as_array().unwrap().is_empty()));
    report(
        "r83-birth.json",
        &json!({"checkpoint":fixture.source.sha256,"checks":observations,"crosses":crosses,"extremes":extremes}),
    )
}
