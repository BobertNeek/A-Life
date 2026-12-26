//! Diploid inheritance, reproduction, and causal expression.

use alife_core::{
    BrainCapacityClass, ChromosomeKind, ContinuousLocus, CreatureGenome, FoundationGeneticIdentity, MutationRecord,
    ScaffoldContractError, Tick, Validate, MAX_CROSSOVER_SEGMENTS,
};
use std::sync::Arc;

fn foundation(foundation_id: u64, family_id: u64, class_id: alife_core::BrainClassId) -> FoundationGeneticIdentity {
    FoundationGeneticIdentity::new(foundation_id, 1, family_id, class_id).unwrap()
}

fn early_mammal(seed: u64) -> CreatureGenome {
    CreatureGenome::early_mammal_founder(seed, foundation(10, 7, BrainCapacityClass::N512_ID)).unwrap()
}

#[test]
fn seeded_reproduction_recombines_both_parents_with_and_without_mutation() {
    let maternal = early_mammal(0xE10_0101);
    let paternal = early_mammal(0xE10_0102);
    let seed = 0xC0FF_EE01;
    let one = CreatureGenome::reproduce(&maternal, &paternal, seed).unwrap();
    let two = CreatureGenome::reproduce(&maternal, &paternal, seed).unwrap();
    assert_eq!(serde_json::to_vec(&one).unwrap(), serde_json::to_vec(&two).unwrap());
    assert!(one.provenance.ordinary_birth);
    assert!(!one.provenance.mutations.is_empty());
    let unmutated = CreatureGenome::reproduce_with_mutation(&maternal, &paternal, seed, false).unwrap();
    assert!(unmutated.provenance.mutations.is_empty());
    for child in [&one, &unmutated] {
        child.express().unwrap();
        assert_eq!(child.parent_genome_ids, vec![maternal.id, paternal.id]);
        assert_eq!(child.provenance.conception_seed, seed);
        assert_eq!(child.provenance.recombination.len(), 6);
        assert!(child.provenance.recombination.iter().all(|record| {
            (1..=MAX_CROSSOVER_SEGMENTS).contains(&record.maternal_segments)
                && (1..=MAX_CROSSOVER_SEGMENTS).contains(&record.paternal_segments)
        }));
    }
    assert!(one.provenance.mutations.iter().all(|record| match record {
        MutationRecord::Continuous { after, lower, upper, .. } => (lower..=upper).contains(&after),
        MutationRecord::Discrete { before, after, .. } => before != after,
        MutationRecord::GeneticWeight { before, after, .. } => before != after,
    }));
    one.validate_contract().unwrap();
}

#[test]
fn ordinary_reproduction_keeps_brain_class_bound_to_the_promoted_foundation() {
    let mut maternal = early_mammal(0xE10_0251);
    let mut paternal = early_mammal(0xE10_0252);
    for parent in [&mut maternal, &mut paternal] {
        parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
    }
    let offspring = CreatureGenome::reproduce(&maternal, &paternal, 0xC1A5_5001).unwrap();
    assert_eq!(offspring.brain.brain_class.maternal.value, offspring.foundation.brain_class_id);
    assert_eq!(offspring.brain.brain_class.paternal.value, offspring.foundation.brain_class_id);
    assert!(offspring
        .provenance
        .mutations
        .iter()
        .all(|record| { !matches!(record, MutationRecord::Discrete { chromosome: ChromosomeKind::Brain, .. }) }));
}

#[test]
fn reproduction_rejects_incompatible_brain_classes_and_foundation_families() {
    let maternal = early_mammal(0xE10_0301);
    let different_class =
        CreatureGenome::early_mammal_founder(0xE10_0302, foundation(11, 7, BrainCapacityClass::N1024_ID)).unwrap();
    assert_eq!(
        CreatureGenome::reproduce(&maternal, &different_class, 9).unwrap_err(),
        ScaffoldContractError::IncompatibleGeneticClass
    );
    let different_family =
        CreatureGenome::early_mammal_founder(0xE10_0303, foundation(12, 99, BrainCapacityClass::N512_ID)).unwrap();
    assert_eq!(
        CreatureGenome::reproduce(&maternal, &different_family, 9).unwrap_err(),
        ScaffoldContractError::IncompatibleGeneticClass
    );
}

#[test]
fn each_chromosome_family_changes_its_causal_phenotype_surface() {
    let baseline = early_mammal(0xE10_0501);
    let expected = baseline.express().unwrap();
    let mut body_variant = baseline.clone();
    body_variant.body.size = ContinuousLocus::mean(0.88, 0.92).unwrap();
    assert_ne!(body_variant.express().unwrap().body, expected.body);
    let mut brain_variant = baseline.clone();
    brain_variant.brain.plasticity = ContinuousLocus::mean(0.82, 0.86).unwrap();
    assert_ne!(brain_variant.express().unwrap().brain_genome, expected.brain_genome);
    let mut chemistry_variant = baseline.clone();
    chemistry_variant.chemistry.reward_sensitivity = ContinuousLocus::mean(0.82, 0.88).unwrap();
    assert_ne!(chemistry_variant.express().unwrap().chemistry, expected.chemistry);
    let mut development_variant = baseline.clone();
    development_variant.development.maturation_rate = ContinuousLocus::mean(0.75, 0.79).unwrap();
    assert_ne!(development_variant.express().unwrap().development, expected.development);
    let mut reproduction_variant = baseline.clone();
    reproduction_variant.reproduction.fertility = ContinuousLocus::mean(0.84, 0.90).unwrap();
    assert_ne!(reproduction_variant.express().unwrap().reproduction, expected.reproduction);
    let mut predisposition_variant = baseline;
    predisposition_variant.predisposition.social_attention = ContinuousLocus::mean(0.82, 0.90).unwrap();
    assert_ne!(predisposition_variant.express().unwrap().predisposition, expected.predisposition);
}

#[test]
fn chromosome_traits_change_live_chemistry_without_replacing_the_graph() {
    use alife_core::{BiochemistryState, BodyEventDelta};
    let baseline = early_mammal(0xE10_6001);
    let before = baseline.express().unwrap();
    let graph = &before.chemistry.biochemical;
    // Every scalar chemistry trait reaches physiology or its actual sleep control.
    for index in 0..10 {
        let mut variant = baseline.clone();
        let loci = [
            &mut variant.chemistry.stress_baseline,
            &mut variant.chemistry.reward_sensitivity,
            &mut variant.chemistry.bonding_sensitivity,
            &mut variant.chemistry.hormone_production,
            &mut variant.chemistry.hormone_decay,
            &mut variant.chemistry.hunger_threshold,
            &mut variant.chemistry.fatigue_threshold,
            &mut variant.chemistry.sleep_threshold,
            &mut variant.chemistry.reproductive_threshold,
            &mut variant.chemistry.brain_atp_efficiency,
        ];
        *loci.into_iter().nth(index).unwrap() = ContinuousLocus::mean(0.95, 0.95).unwrap();
        let after = variant.express().unwrap();
        if index == 7 {
            assert!(
                after.brain_genome.cognitive_architecture().sleep_trigger_threshold()
                    > before.brain_genome.cognitive_architecture().sleep_trigger_threshold()
            );
            assert_eq!(
                after.brain_genome.developmental_schedule.sleep_pressure_maturation_gate,
                before.brain_genome.developmental_schedule.sleep_pressure_maturation_gate
            );
        } else if index == 8 {
            assert!(after.chemistry.reproductive_threshold > before.chemistry.reproductive_threshold);
            assert_ne!(
                &after.chemistry.biochemical, graph,
                "reproductive_threshold must modulate biochemical phenotype expression"
            );
        } else if index == 9 {
            let advance = |p: &alife_core::CreaturePhenotype| {
                BiochemistryState::new_with_age(p, Tick(1800), Tick(1800))
                    .unwrap()
                    .advance_with_age(Tick(1812), Tick(1812), BodyEventDelta::zero(), p)
                    .unwrap()
                    .body
                    .energy
            };
            assert!(advance(&after) > advance(&before));
        } else {
            assert_ne!(&after.chemistry.biochemical, graph, "unwired chemistry trait {index}");
        }
    }
    for index in 0..4 {
        let mut variant = baseline.clone();
        let loci = [
            &mut variant.predisposition.food_attraction,
            &mut variant.predisposition.hazard_aversion,
            &mut variant.predisposition.social_attention,
            &mut variant.predisposition.novelty_bias,
        ];
        *loci.into_iter().nth(index).unwrap() = ContinuousLocus::mean(0.95, 0.95).unwrap();
        assert_ne!(&variant.express().unwrap().chemistry.biochemical, graph, "unwired temperament trait {index}");
    }
    let mut fast = baseline.clone();
    fast.development.maturation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
    let fast = fast.express().unwrap();
    assert_ne!(fast.development.maturation_duration_ticks, before.development.maturation_duration_ticks);
    assert_eq!(
        alife_core::PassiveBodyUpkeepPolicy::maximum_lifespan_ticks(&fast),
        alife_core::PassiveBodyUpkeepPolicy::maximum_lifespan_ticks(&before)
    );
    assert_eq!(
        alife_core::PassiveBodyUpkeepPolicy::reserve_horizon_ticks(&fast),
        alife_core::PassiveBodyUpkeepPolicy::reserve_horizon_ticks(&before)
    );
}

#[test]
fn chemical_rate_mutations_preserve_small_doses_and_still_vary() {
    use alife_core::AlleleSide;
    let mut parents = [early_mammal(41), early_mammal(42)];
    let doses = [0.00005624_f32, -0.0000937_f32];
    for parent in &mut parents {
        parent.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
        parent.chemistry.graph.calibrate_founder_signals().unwrap();
        for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
            for (i, dose) in doses.into_iter().enumerate() {
                parent.chemistry.graph = parent.chemistry.graph.clone().with_emitter_gain(side, i, dose).unwrap();
            }
        }
    }
    let child = CreatureGenome::reproduce(&parents[0], &parents[1], 43).unwrap();
    let inherited = child.chemistry.graph.expressed();
    for (i, dose) in doses.into_iter().enumerate() {
        let gain = inherited.emitters()[i].gain;
        assert_ne!(gain, dose);
        assert!((0.75..=1.25).contains(&(gain / dose)));
    }
    let source = parents[0].chemistry.graph.expressed();
    for (old, new) in source.species().iter().zip(inherited.species()) {
        let loss = 1.0 - old.decay_retention;
        assert!((old.decay_retention - new.decay_retention).abs() <= 0.25 * loss.max(1e-5) + f32::EPSILON);
    }
}

#[test]
fn homologous_chemistry_and_brain_settings_recombine_and_survive_extreme_mutation() {
    use alife_core::{AlleleSide, BiologicalValueProfile};
    let mut mother = early_mammal(0xE10_6101);
    let mut father = early_mammal(0xE10_6102);
    // New founders opt into the revised distance birth prior. Exercise the
    // actual legacy omitted-construction shape separately from those parents.
    let mut legacy = mother.clone();
    legacy.brain.construction = Default::default();
    let legacy_json = serde_json::to_value(&legacy).unwrap();
    assert!(legacy_json["brain"].get("construction").is_none());
    let restored: CreatureGenome = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(restored.express().unwrap(), legacy.express().unwrap());
    let profile = BiologicalValueProfile { energy: 0.8, ..BiologicalValueProfile::default() };
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        mother.chemistry.graph = mother.chemistry.graph.clone().with_value_profile(side, profile).unwrap();
        father.chemistry.graph = father.chemistry.graph.clone().with_reaction_rate(side, 0, 0.9).unwrap();
    }
    // Birth must preserve inherited construction parameters.
    let architecture = alife_core::genome::CognitiveArchitectureGenomeParameters::try_new_v1(
        1, 4, 2, 16, 0.37, 4, 16, 16, 8, 2, 0.4, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3,
    )
    .unwrap();
    for parent in [&mut mother, &mut father] {
        parent.brain.construction.maternal_architecture = architecture;
        parent.brain.construction.paternal_architecture = architecture;
        parent.reproduction.mutation_rate = ContinuousLocus::mean(0.0, 0.0).unwrap();
    }
    use alife_core::genome::ActionCandidateCreditProfileV1;
    for parent in [&mut mother, &mut father] {
        parent.brain.construction.maternal_learning = parent
            .brain
            .construction
            .maternal_learning
            .with_action_candidate_credit_profile(ActionCandidateCreditProfileV1::SignedConsequences)
            .unwrap();
        parent.brain.construction.paternal_learning = parent
            .brain
            .construction
            .paternal_learning
            .with_action_candidate_credit_profile(ActionCandidateCreditProfileV1::SignedChoiceReadouts)
            .unwrap();
    }
    let mut inherited_profiles = [false; 2];
    for seed in 7001..7017 {
        let child = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
        let profile =
            child.express().unwrap().brain_genome.plasticity_parameters().action_candidate_credit_profile().unwrap();
        inherited_profiles[usize::from(profile.raw() - 1)] = true;
    }
    assert_eq!(inherited_profiles, [true, true]);
    let child = CreatureGenome::reproduce(&mother, &father, 7001).unwrap();
    let expressed = child.express().unwrap();
    assert_eq!(expressed.brain_genome.cognitive_architecture().predictor_learning_rate(), 0.37);
    assert!(
        (expressed.chemistry.biochemical.value_profile().energy
            - (0.8 + alife_core::BiologicalValueProfile::default().energy) * 0.5)
            .abs()
            < 1e-6
    );
    // A narrow parent window must remain viable when crossed or mutated backwards.
    for parent in [&mut mother, &mut father] {
        parent.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
        parent.development.critical_period_open = ContinuousLocus::mean(0.499, 0.499).unwrap();
        parent.development.critical_period_close = ContinuousLocus::mean(0.501, 0.501).unwrap();
    }
    for seed in 1..=32 {
        let child = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
        child.validate_contract().unwrap();
        child.express().unwrap();
        assert!(child.provenance.mutations.iter().any(|mutation| matches!(mutation,
            MutationRecord::Continuous{chromosome:ChromosomeKind::Chemistry,locus_index,..} if *locus_index>=256)));
        let restored: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&child).unwrap()).unwrap();
        assert_eq!(restored.express().unwrap(), child.express().unwrap());
    }
}

#[test]
fn reproductive_threshold_and_temperature_tolerance_modulate_chemistry_symmetrically_and_roundtrip() {
    use alife_core::{BiochemistryState, BodyEventDelta, N2048ExperimentalGraphV1, SensorChannelKind, SensorProfile};
    let baseline_genome = early_mammal(0xE10_7001);
    let baseline = baseline_genome.express().unwrap();
    // Baseline founder keeps N2048 Interoception receptor_count == 16 and anchored digest intact.
    let n2048_founder =
        CreatureGenome::early_mammal_founder(0xE10_7002, foundation(20, 7, BrainCapacityClass::N2048_ID))
            .unwrap()
            .express()
            .unwrap();
    let intero_gene = n2048_founder
        .brain_genome
        .sensor_layout
        .channels
        .iter()
        .find(|gene| gene.kind == SensorChannelKind::Interoception)
        .unwrap();
    assert_eq!(intero_gene.receptor_count, 16);
    assert_eq!(
        N2048ExperimentalGraphV1::fresh_anchored_v2(SensorProfile::GroundedObjectSlotsV1)
            .unwrap()
            .selected_recipe_digest(),
        N2048ExperimentalGraphV1::anchored_recipe_digest()
    );
    // 1. Symmetric genetic modulation of reproductive_threshold (low < baseline < high).
    let mut low_repro_genome = baseline_genome.clone();
    low_repro_genome.chemistry.reproductive_threshold = ContinuousLocus::mean(0.30, 0.30).unwrap();
    let mut high_repro_genome = baseline_genome.clone();
    high_repro_genome.chemistry.reproductive_threshold = ContinuousLocus::mean(0.90, 0.90).unwrap();
    let low_repro = low_repro_genome.express().unwrap();
    let high_repro = high_repro_genome.express().unwrap();
    assert_ne!(low_repro.chemistry.biochemical, baseline.chemistry.biochemical);
    assert_ne!(high_repro.chemistry.biochemical, baseline.chemistry.biochemical);
    let adult_tick = Tick(4_080);
    let mild_mating = BodyEventDelta { mating_opportunity: 0.45, ..BodyEventDelta::zero() };
    let drive_for = |p: &alife_core::CreaturePhenotype| {
        BiochemistryState::new(p, Tick(4_079))
            .unwrap()
            .advance(adult_tick, mild_mating, p)
            .unwrap()
            .homeostasis
            .drives
            .reproductive_drive
    };
    let low_drive = drive_for(&low_repro);
    let base_drive = drive_for(&baseline);
    let high_drive = drive_for(&high_repro);
    assert!(
        low_drive > base_drive && base_drive > high_drive,
        "reproductive_threshold must modulate reproductive_drive symmetrically: low={low_drive}, base={base_drive}, high={high_drive}"
    );
    // High-threshold lineages still reach hormone_ready under sustained strong courtship (never sterile).
    let mut high_state = BiochemistryState::new(&high_repro, Tick(4_076)).unwrap();
    for tick in 4_077..=4_080 {
        high_state = high_state
            .advance(Tick(tick), BodyEventDelta { mating_opportunity: 1.0, ..BodyEventDelta::zero() }, &high_repro)
            .unwrap();
    }
    assert!(
        high_state.reproduction.hormone_ready && high_state.reproduction.ready,
        "high reproductive_threshold must remain reachable under sustained courtship: {:?}",
        high_state.reproduction
    );
    // 2. Symmetric genetic modulation of temperature_tolerance (low < baseline < high).
    let mut sensitive_genome = baseline_genome.clone();
    sensitive_genome.body.temperature_tolerance = ContinuousLocus::mean(0.15, 0.15).unwrap();
    let mut hardy_genome = baseline_genome.clone();
    hardy_genome.body.temperature_tolerance = ContinuousLocus::mean(0.85, 0.85).unwrap();
    let sensitive = sensitive_genome.express().unwrap();
    let hardy = hardy_genome.express().unwrap();
    assert_ne!(sensitive.chemistry.biochemical, baseline.chemistry.biochemical);
    assert_ne!(hardy.chemistry.biochemical, baseline.chemistry.biochemical);
    let thermal_step = |p: &alife_core::CreaturePhenotype| {
        let mut state = BiochemistryState::new(p, Tick(4_070)).unwrap();
        for tick in 4_071..=4_080 {
            state = state
                .advance(Tick(tick), BodyEventDelta { temperature_stress: 0.04, ..BodyEventDelta::zero() }, p)
                .unwrap();
        }
        (state.homeostasis.drives.temperature_stress, state.homeostasis.hormones.cortisol)
    };
    let (sens_temp, sens_cort) = thermal_step(&sensitive);
    let (base_temp, base_cort) = thermal_step(&baseline);
    let (hardy_temp, hardy_cort) = thermal_step(&hardy);
    assert!(
        sens_temp > base_temp && base_temp > hardy_temp,
        "temperature_tolerance must modulate temperature_stress symmetrically: sens={sens_temp}, base={base_temp}, hardy={hardy_temp}"
    );
    assert!(
        sens_cort > base_cort && base_cort > hardy_cort,
        "temperature_tolerance must modulate thermal cortisol symmetrically: sens={sens_cort}, base={base_cort}, hardy={hardy_cort}"
    );
    // 3. Mutated genomes and advanced biochemistry round-trip through JSON identically.
    let bio = BiochemistryState::new(&hardy, Tick(4_080)).unwrap();
    let after_step = bio.advance(Tick(4_081), BodyEventDelta::zero(), &hardy).unwrap();
    for (genome, state) in [(&low_repro_genome, high_state), (&hardy_genome, bio), (&sensitive_genome, after_step)] {
        let restored_genome: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(genome).unwrap()).unwrap();
        assert_eq!(restored_genome.express().unwrap(), genome.express().unwrap());
        let restored_bio: BiochemistryState = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(restored_bio, state);
    }
}

fn n2048_parent(seed: u64) -> CreatureGenome {
    CreatureGenome::early_mammal_founder(seed, foundation(10, 7, BrainCapacityClass::N2048_ID)).unwrap()
}

#[test]
fn expression_preserves_branch_requirements_and_bounds_motor_geometry_after_crossover() {
    use alife_core::genome::CognitiveArchitectureGenomeParameters;
    let mut a = n2048_parent(211);
    let mut b = n2048_parent(212);
    let legacy = CognitiveArchitectureGenomeParameters::try_new_v1(
        4, 16, 4, 32, 0.0, 4, 256, 14, 64, 4, 0.6, 0.25, 0.5, 0.01, 0.01, 0.01, 0.01,
    )
    .unwrap();
    let orientation = legacy.with_grounded_orientation_v3(5).unwrap().with_grip_proprioception_v5().unwrap();
    for parent in [&mut a, &mut b] {
        parent.brain.construction.n2048_germline_branches = Some(579);
        parent.brain.construction.maternal_architecture = legacy;
        parent.brain.construction.paternal_architecture = orientation;
    }
    let mut layouts = std::collections::BTreeSet::new();
    for seed in 51..91 {
        let child = CreatureGenome::reproduce_with_mutation(&a, &b, seed, false).unwrap();
        let expressed = child.express().unwrap();
        let arch = expressed.brain_genome.cognitive_architecture();
        layouts.insert(arch.motor_layout_schema_version());
        assert_eq!(arch.dendritic_branch_capacity(), 579);
        assert_eq!(child.brain.construction.maternal_architecture.dendritic_branch_capacity(), 14);
        assert_eq!(child.brain.construction.paternal_architecture.dendritic_branch_capacity(), 14);
        assert!(arch.grip_proprioception());
        assert!(arch.motor_head_width() * u16::from(arch.motor_head_count()) <= 224);
        assert_eq!(arch.predictor_learning_rate(), 0.0);
        let saved = serde_json::to_vec(&child).unwrap();
        let restored: CreatureGenome = serde_json::from_slice(&saved).unwrap();
        assert_eq!(restored.express().unwrap(), expressed);
    }
    assert_eq!(layouts, [1, 3].into_iter().collect());
    a.brain.construction.n2048_germline_branches = Some(4097);
    assert!(a.express().is_err());
}

#[test]
fn expression_assigns_stable_learning_loci_with_optional_memory_extensions() {
    let mut a = n2048_parent(201);
    let mut b = n2048_parent(202);
    for parent in [&mut a, &mut b] {
        parent.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
    }
    let legacy = CreatureGenome::reproduce(&a, &b, 331).unwrap();
    for parent in [&mut a, &mut b] {
        let c = &mut parent.brain.construction;
        c.maternal_architecture = c.maternal_architecture.with_memory_candidate_bound_v4(0.3).unwrap();
        c.set_episodic_capacity(128).unwrap();
    }
    let extended = CreatureGenome::reproduce(&a, &b, 331).unwrap();
    let before = |child: &CreatureGenome, index| {
        child.provenance.mutations.iter().find_map(|record| match record {
            MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, locus_index, before, .. }
                if *locus_index == index =>
            {
                Some(*before)
            }
            _ => None,
        })
    };
    for (index, expected) in
        [(81, 0.95), (82, 0.01), (83, 0.001), (84, 0.25), (85, -2.0), (86, 2.0), (89, 0.5), (90, 0.2), (97, -0.5)]
    {
        assert_eq!(before(&legacy, index), Some(expected), "legacy locus {index}");
        assert_eq!(before(&extended, index), Some(expected), "extended locus {index}");
    }
    for index in [98, 99] {
        assert!(before(&legacy, index).is_none());
        assert!(before(&extended, index).is_some());
    }
}

#[test]
fn expression_reconstructs_signed_regional_allocations_and_retains_legacy_genomes() {
    use alife_core::NeuralAllocationV1;
    let original = n2048_parent(101);
    for offset in [-16_i16, -1, 1, 16] {
        let mut child = original.clone();
        let allocation = NeuralAllocationV1 {
            sensory: offset,
            association: -offset,
            working_context: offset,
            recurrent_edges: offset * 12,
            episodic_capacity: 512,
        };
        child.brain.inherit_allocation(allocation).unwrap();
        assert_eq!(child.express().unwrap().brain_genome.neural_allocation, allocation);
        let restored: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&child).unwrap()).unwrap();
        assert_eq!(restored.brain.neural_allocation().unwrap(), allocation);
    }
    for seed in 11..43 {
        let child = CreatureGenome::reproduce_with_mutation(&original, &n2048_parent(102), seed, false).unwrap();
        assert_eq!(child.brain.neural_allocation().unwrap(), NeuralAllocationV1::default());
    }
    let mut legacy = original;
    legacy.brain.construction.n2048_germline_branches = None;
    legacy.brain.association_lobe_ratio = ContinuousLocus::mean(1.0, 1.0).unwrap();
    assert_eq!(legacy.brain.neural_allocation().unwrap(), NeuralAllocationV1::default());
    assert!(!serde_json::to_string(&legacy.express().unwrap().brain_genome).unwrap().contains("neural_allocation"));
}

#[test]
fn expression_keeps_all_chemical_lanes_at_both_sensory_extremes() {
    let mut parent = n2048_parent(2048);
    use alife_core::{DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorEncoderSourceGroup, SensorProfile};
    let mut vision = Vec::new();
    let mut reference = None;
    for (sensitivity, expected) in [(0., 16), (0.5, 16), (1., 24)] {
        parent.brain.receptor_sensitivity = ContinuousLocus::mean(sensitivity, sensitivity).unwrap();
        parent.body.sensory_acuity = ContinuousLocus::mean(sensitivity, sensitivity).unwrap();
        let genome = parent.express().unwrap().brain_genome;
        let channels = &genome.sensor_layout.channels;
        assert_eq!(channels[0].receptor_count, expected);
        vision.push(channels[1].receptor_count);
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let brain = PhenotypeCompiler::compile(
            &genome,
            &BrainCapacityClass::n2048(),
            &dev,
            SensorProfile::GroundedTerrainVisionV1,
        )
        .unwrap();
        let mut routes = brain
            .sensor_encoder()
            .assignments()
            .iter()
            .filter(|a| a.source_group() == SensorEncoderSourceGroup::Homeostasis)
            .map(|a| (a.source_index(), a.target_neuron()))
            .collect::<Vec<_>>();
        routes.sort_unstable();
        assert_eq!(routes.len(), usize::from(expected));
        for i in 0..expected.min(22) {
            assert!(routes.iter().any(|(lane, _)| *lane == i));
        }
        let inherited = reference.get_or_insert_with(|| routes.clone());
        assert!(inherited.iter().all(|point| routes.contains(point)));
    }
    assert_eq!(vision, [32, 64, 96]);
}

#[test]
fn expression_reconstructs_sensory_counts_without_chemical_gene_changes() {
    let parent = n2048_parent(224);
    // Sweep all 65 external vision widths, including combined high and low
    // acuity. The other channels have different rounding boundaries.
    for index in 0..=128 {
        let dose = index as f32 / 128.;
        for acuity in [0., 0.515, dose, 1.] {
            let mut donor = parent.clone();
            donor.body.sensory_acuity = ContinuousLocus::mean(acuity, acuity).unwrap();
            donor.brain.receptor_sensitivity = ContinuousLocus::mean(dose, dose).unwrap();
            let expected = donor.express().unwrap().brain_genome.sensor_layout;
            let mut imported = parent.clone();
            imported.inherit_receptor_counts(&expected).unwrap();
            assert_eq!(imported.express().unwrap().brain_genome.sensor_layout, expected, "dose {dose}");
            assert_eq!(imported.chemistry, parent.chemistry);
            if dose == 1. {
                assert!(expected.channels[0].receptor_count >= 22);
            }
        }
    }
    let mut copy = parent.clone();
    let mut layout = parent.express().unwrap().brain_genome.sensor_layout;
    copy.inherit_receptor_counts(&layout).unwrap();
    assert_eq!(copy, parent);
    layout.channels[2].receptor_count = 1;
    assert!(copy.inherit_receptor_counts(&layout).is_err());
    assert_eq!(copy, parent);
}

#[test]
fn expression_keeps_legal_narrow_bounds_and_zero_sleep_transfer() {
    let mut parent = n2048_parent(230);
    let mut wire = serde_json::to_value(parent.brain.construction.maternal_learning).unwrap();
    wire["fast_min"] = serde_json::json!(7.9999);
    wire["fast_max"] = serde_json::json!(8.);
    wire["sleep_staging_rate"] = serde_json::json!(0.);
    wire["base_learning_rate"] = serde_json::json!(1e-8);
    wire["sleep_weight_limit"] = serde_json::json!(1e-8);
    parent.brain.construction.maternal_learning = serde_json::from_value(wire).unwrap();
    parent.brain.construction.paternal_learning = parent.brain.construction.maternal_learning;
    let expressed = parent.express().unwrap();
    assert_eq!(expressed.brain_genome.plasticity_parameters().fast_bounds(), (7.9999, 8.));
    assert_eq!(expressed.brain_genome.plasticity_parameters().sleep_staging_rate(), 0.);
    let mut other = n2048_parent(231);
    other.brain.construction = parent.brain.construction.clone();
    let offspring = CreatureGenome::reproduce_with_mutation(&parent, &other, 237, false).unwrap();
    let child = offspring.express().unwrap();
    assert_eq!(child.brain_genome.plasticity_parameters(), expressed.brain_genome.plasticity_parameters());
}

#[test]
fn expression_keeps_a_whole_wiring_template_and_rejects_invalid_addresses() {
    use alife_core::dendritic::{InheritedNeuralWiring, SparseNeuralEdge};
    let mut a = n2048_parent(234);
    let mut b = n2048_parent(235);
    for (parent, site) in [(&mut a, 2), (&mut b, 4)] {
        let c = &mut parent.brain.construction;
        c.n2048_germline_branches = Some(1);
        c.inherited_wiring = Some(Arc::new(InheritedNeuralWiring {
            dendritic_branches: alife_core::DendriticBranchSet::new(vec![alife_core::DendriticBranch::new(
                site,
                0.,
                1.,
                vec![
                    alife_core::DendriticInputRef::new(1, 0.5).unwrap(),
                    alife_core::DendriticInputRef::new(2, 0.5).unwrap(),
                ],
            )
            .unwrap()])
            .unwrap(),
            vnext_config: Default::default(),
            vnext_sparse_edges: vec![SparseNeuralEdge { source: site, target: 3, route: 0, weight: 0.5 }],
        }));
    }
    let mut sites = std::collections::BTreeSet::new();
    for seed in 100..125 {
        let child = CreatureGenome::reproduce_with_mutation(&a, &b, seed, false).unwrap();
        let genome = child.express().unwrap().brain_genome;
        let wiring = genome.inherited_wiring.as_deref().unwrap();
        let site = wiring.dendritic_branches.branches()[0].target;
        assert_eq!(site, wiring.vnext_sparse_edges[0].source);
        sites.insert(site);
        let saved = serde_json::to_vec(&child).unwrap();
        let restored: CreatureGenome = serde_json::from_slice(&saved).unwrap();
        assert_eq!(restored.express().unwrap().brain_genome, genome);
    }
    assert_eq!(sites, [2, 4].into_iter().collect());
    let mut invalid = a.clone();
    let wiring = invalid.brain.construction.inherited_wiring.as_mut().unwrap();
    Arc::make_mut(wiring).vnext_sparse_edges[0].source = 2048;
    assert_eq!(invalid.validate_contract(), Err(ScaffoldContractError::InvalidSparseProjectionSchema));
    a.validate_contract().unwrap();
    b.brain.construction.n2048_germline_branches = Some(2);
    assert_eq!(b.validate_contract(), Err(ScaffoldContractError::IncompatibleGeneticClass));
}

#[test]
fn expression_procedural_priors_change_weights_without_touching_coordinates_for_distance() {
    use alife_core::{DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorProfile};
    let capacity = BrainCapacityClass::n2048();
    let compile = |parent: &CreatureGenome| {
        let g = parent.express().unwrap().brain_genome;
        let d = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
        PhenotypeCompiler::compile(&g, &capacity, &d, SensorProfile::GroundedTerrainVisionV1).unwrap()
    };
    let parent = n2048_parent(199);
    let reference = compile(&parent);
    let mut distance = parent.clone();
    distance.brain.construction.maternal_distance_gain = 3.;
    distance.brain.construction.paternal_distance_gain = 3.;
    let changed = compile(&distance);
    assert!(reference
        .synapses()
        .iter()
        .zip(changed.synapses())
        .all(|(a, b)| (a.source(), a.target(), a.kind()) == (b.source(), b.target(), b.kind())));
    assert!(reference.synapses().iter().zip(changed.synapses()).any(|(a, b)| a.genetic_weight() != b.genetic_weight()
        && matches!(a.kind(), alife_core::CompiledSynapseKind::Decoder(_))));
    let mut variation = parent;
    variation.brain.genetic_weight_variation = ContinuousLocus::mean(1., 1.).unwrap();
    let changed = compile(&variation);
    assert!(reference.synapses().iter().zip(changed.synapses()).any(|(a, b)| a.genetic_weight() != b.genetic_weight()
        && matches!(a.kind(), alife_core::CompiledSynapseKind::Recurrent)));
}

#[test]
fn expression_journals_stored_alleles_after_mixed_layout_and_weight_bound_repairs() {
    use alife_core::AlleleSide;
    let mut a = n2048_parent(141);
    let mut b = n2048_parent(142);
    for parent in [&mut a, &mut b] {
        parent.reproduction.mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
        parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
        let c = &mut parent.brain.construction;
        c.paternal_architecture = c.maternal_architecture.with_grounded_orientation_v3(5).unwrap();
    }
    let mut checked = std::collections::BTreeSet::new();
    for seed in 100..132 {
        let child = CreatureGenome::reproduce(&a, &b, seed).unwrap();
        let c = &child.brain.construction;
        for event in child.provenance.mutations {
            let MutationRecord::Continuous {
                chromosome: ChromosomeKind::Brain,
                locus_index,
                allele,
                before,
                after,
                ..
            } = event
            else {
                continue;
            };
            let (arch, learning) = match allele {
                AlleleSide::Maternal => (c.maternal_architecture, c.maternal_learning),
                AlleleSide::Paternal => (c.paternal_architecture, c.paternal_learning),
            };
            let stored = match locus_index {
                68 => f32::from(arch.motor_head_count()),
                85 => learning.fast_bounds().0,
                86 => learning.fast_bounds().1,
                _ => continue,
            };
            assert_eq!(after, stored);
            assert_ne!(before, after);
            checked.insert(locus_index);
        }
    }
    assert_eq!(checked, [68, 85, 86].into_iter().collect());
}

#[test]
fn expression_custom_template_competes_for_slots_without_losing_requested_alleles() {
    use alife_core::dendritic::{InheritedNeuralWiring, SparseNeuralEdge};
    let mut parent = n2048_parent(907);
    parent
        .brain
        .inherit_allocation(alife_core::NeuralAllocationV1 {
            sensory: 16,
            association: -16,
            working_context: 16,
            recurrent_edges: 192,
            ..Default::default()
        })
        .unwrap();
    let requested = parent.brain.neural_allocation().unwrap();
    let mut raw = serde_json::to_value(parent.brain.construction.maternal_architecture).unwrap();
    raw["motor_head_width"] = serde_json::json!(224);
    let c = &mut parent.brain.construction;
    c.maternal_architecture = serde_json::from_value(raw).unwrap();
    c.paternal_architecture = c.maternal_architecture;
    for slots in [1024, 900, 400, 53, 4, 1, 0] {
        let count = alife_core::MAX_VNEXT_SPARSE_EDGES - slots;
        parent.brain.construction.inherited_wiring = Some(Arc::new(InheritedNeuralWiring {
            dendritic_branches: Default::default(),
            vnext_config: Default::default(),
            vnext_sparse_edges: (0..count as u32)
                .map(|source| SparseNeuralEdge { source, target: 1500, route: 1, weight: 0.25 })
                .collect(),
        }));
        let child = CreatureGenome::reproduce_with_mutation(&parent, &parent, 146, false).unwrap();
        assert_eq!(child.brain.neural_allocation().unwrap(), requested);
        assert_eq!(child.brain.construction.maternal_architecture.motor_head_width(), 224);
        let expressed = child.express().unwrap().brain_genome;
        let a = expressed.neural_allocation;
        let width = expressed.cognitive_architecture().motor_head_width();
        let used = (a.sensory * 2 - a.association + a.working_context * 2 + a.recurrent_edges) as usize
            + 2 * usize::from(width - 8);
        assert_eq!(used, slots.min(704));
        assert_eq!(expressed.inherited_wiring.unwrap().vnext_sparse_edges.len(), count);
    }
}

#[test]
fn new_2048_motor_width_mutations_protect_the_founder_and_preserve_legacy_alleles() {
    use alife_core::AlleleSide;
    for (width, limit) in [(4, 4), (8, 8), (9, 8)] {
        let mut parents = [n2048_parent(301), n2048_parent(302)];
        for parent in &mut parents {
            let c = &mut parent.brain.construction;
            let mut raw = serde_json::to_value(c.maternal_architecture).unwrap();
            raw["motor_head_width"] = serde_json::json!(width);
            c.maternal_architecture = serde_json::from_value(raw).unwrap();
            c.paternal_architecture = c.maternal_architecture;
            parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
            parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.1, 0.1).unwrap();
        }
        let [a, b] = parents;
        let unmutated = CreatureGenome::reproduce_with_mutation(&a, &b, 7, false).unwrap();
        let saved: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&unmutated).unwrap()).unwrap();
        assert_eq!(saved.express().unwrap().brain_genome.cognitive_architecture().motor_head_width(), width);

        let mut observed = std::collections::BTreeSet::new();
        for seed in 1..=12 {
            let child = CreatureGenome::reproduce(&a, &b, seed).unwrap();
            let c = &child.brain.construction;
            for (side, arch) in
                [(AlleleSide::Maternal, c.maternal_architecture), (AlleleSide::Paternal, c.paternal_architecture)]
            {
                let stored = arch.motor_head_width();
                observed.insert(stored);
                let journal: Vec<_> = child
                    .provenance
                    .mutations
                    .iter()
                    .filter_map(|record| match *record {
                        MutationRecord::Continuous {
                            chromosome: ChromosomeKind::Brain,
                            locus_index: 69,
                            allele,
                            before,
                            after,
                            ..
                        } if allele == side => Some((before, after)),
                        _ => None,
                    })
                    .collect();
                let expected = (stored != width).then_some((f32::from(width), f32::from(stored)));
                assert_eq!(journal, expected.as_slice());
            }
        }
        assert_eq!(observed, [limit, width + 1].into());
    }
}

#[test]
fn n2048_structural_mutations_scale_with_the_inherited_budget() {
    let mut parent = n2048_parent(303);
    parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
    for delta in [0.0, 0.1] {
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(delta, delta).unwrap();
        let child = CreatureGenome::reproduce(&parent, &parent, 17).unwrap();
        let c = child.brain.construction;
        for arch in [c.maternal_architecture, c.paternal_architecture] {
            let branches = arch.dendritic_branch_capacity().abs_diff(512);
            let proposals = arch.structural_candidate_budget().abs_diff(32);
            assert_eq!((branches, proposals), if delta == 0.0 { (0, 0) } else { (51, 3) });
        }
    }
}

#[test]
fn n2048_small_rate_mutations_take_local_steps_in_both_directions() {
    use std::collections::BTreeSet;
    let rates = BTreeSet::from([73, 77, 78, 79, 80, 82, 83]);
    let mut parent = n2048_parent(304);
    parent.reproduction.mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
    parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.1, 0.1).unwrap();
    let mut increased = BTreeSet::new();
    let mut decreased = BTreeSet::new();
    for seed in 1..=12 {
        let child = CreatureGenome::reproduce(&parent, &parent, seed).unwrap();
        for record in child.provenance.mutations {
            if let MutationRecord::Continuous {
                chromosome: ChromosomeKind::Brain, locus_index, before, after, ..
            } = record
            {
                if rates.contains(&locus_index) {
                    assert!((after - before).abs() <= 0.10 * before.abs().max(0.001) + 1e-7);
                    if after > before {
                        increased.insert(locus_index);
                    } else {
                        decreased.insert(locus_index);
                    }
                }
            }
        }
    }
    assert_eq!(increased, rates);
    assert_eq!(decreased, rates);
}

fn assert_n2048_protected_bounds(child: &CreatureGenome, check_optional: bool) {
    let brain = &child.brain;
    for (name, locus, floor) in [
        ("sensory_lobe_ratio", brain.sensory_lobe_ratio, 0.20_f32),
        ("association_lobe_ratio", brain.association_lobe_ratio, 0.26),
        ("working_memory_ratio", brain.working_memory_ratio, 0.10),
        ("connectivity_density", brain.connectivity_density, 0.45),
        ("plasticity", brain.plasticity, 0.10),
        ("receptor_sensitivity", brain.receptor_sensitivity, 0.50),
    ] {
        assert!(locus.maternal >= floor, "{name} maternal {} < {floor}", locus.maternal);
        assert!(locus.paternal >= floor, "{name} paternal {} < {floor}", locus.paternal);
    }
    let c = &brain.construction;
    for (side, arch) in [("maternal", c.maternal_architecture), ("paternal", c.paternal_architecture)] {
        assert!(arch.motor_head_width() >= 8);
        assert!(arch.attention_capacity() <= 2, "{side} attention_capacity {} > 2", arch.attention_capacity());
        assert!(arch.active_concept_limit() >= 16, "{side} active_concept_limit {} < 16", arch.active_concept_limit());
        assert!(arch.active_gap_limit() >= 4, "{side} active_gap_limit {} < 4", arch.active_gap_limit());
        assert!(arch.predictor_capacity() >= 16, "{side} predictor_capacity {} < 16", arch.predictor_capacity());
        assert!(
            (0.001..=0.05).contains(&arch.predictor_learning_rate()),
            "{side} predictor_learning_rate {} outside 0.001..=0.05",
            arch.predictor_learning_rate()
        );
        assert!(arch.sleep_replay_rate() >= 0.05, "{side} arch.sleep_replay_rate {}", arch.sleep_replay_rate());
        assert!(
            arch.sleep_consolidation_rate() >= 0.05,
            "{side} arch.sleep_consolidation_rate {}",
            arch.sleep_consolidation_rate()
        );
        assert!(arch.attention_learning_rate() >= 0.001);
        assert!(arch.concept_learning_rate() >= 0.001);
        assert!(arch.motor_learning_rate() >= 0.001);
        assert!(arch.structural_learning_rate() >= 0.001);
        if check_optional {
            assert!(
                arch.memory_candidate_bound() >= 0.125,
                "{side} memory_candidate_bound {} < 0.125",
                arch.memory_candidate_bound()
            );
        }
    }
    for (side, learn) in [("maternal", c.maternal_learning), ("paternal", c.paternal_learning)] {
        assert!(learn.eligibility_decay() >= 0.5, "{side} eligibility_decay {}", learn.eligibility_decay());
        assert!(
            (0.001..=0.03).contains(&learn.base_learning_rate()),
            "{side} base_learning_rate {} outside 0.001..=0.03",
            learn.base_learning_rate()
        );
        assert!(learn.sleep_replay_rate() >= 0.05, "{side} learning.sleep_replay_rate {}", learn.sleep_replay_rate());
        assert!(learn.sleep_staging_rate() >= 0.05, "{side} sleep_staging_rate {}", learn.sleep_staging_rate());
    }
    if check_optional {
        let ep = c.episodic_capacity_log2.expect("explicit episodic_capacity_log2 should stay present");
        assert!(ep.maternal >= 8.0, "episodic_capacity_log2 maternal {} < 8.0", ep.maternal);
        assert!(ep.paternal >= 8.0, "episodic_capacity_log2 paternal {} < 8.0", ep.paternal);
        assert!(c.episodic_capacity().unwrap() >= 256);
    } else {
        assert!(c.episodic_capacity_log2.is_none());
    }
}

#[test]
fn n2048_spontaneous_mutations_protect_all_guarded_loci_and_stay_reachable() {
    // Ordinary crosses keep the optional memory genes absent.
    let mut ord_a = n2048_parent(3101);
    let mut ord_b = n2048_parent(3102);
    for generation in 0..8_u64 {
        let child_a = CreatureGenome::reproduce(&ord_a, &ord_b, 4001 + generation * 2).unwrap();
        let child_b = CreatureGenome::reproduce(&ord_b, &ord_a, 4002 + generation * 2).unwrap();
        for child in [&child_a, &child_b] {
            child.validate_contract().unwrap();
            assert_n2048_protected_bounds(child, false);
            assert!(child.provenance.mutations.iter().all(|m| !matches!(
                m,
                MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, locus_index: 98 | 99, .. }
            )));
            let expressed = child.express().unwrap().brain_genome;
            assert!(expressed.plasticity_mask.hebbian_enabled);
            assert!(expressed.plasticity_mask.oja_enabled);
            let alloc = expressed.neural_allocation;
            assert!(alloc.sensory >= 0 && alloc.association >= 0 && alloc.working_context >= 0);
            assert!(alloc.recurrent_edges >= 0 && alloc.episodic_capacity >= 256);
        }
        ord_a = child_a;
        ord_b = child_b;
    }

    // Force every mutation with both optional memory genes present.
    let mut ext_a = n2048_parent(3201);
    let mut ext_b = n2048_parent(3202);
    for parent in [&mut ext_a, &mut ext_b] {
        parent.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
        let c = &mut parent.brain.construction;
        c.maternal_architecture = c.maternal_architecture.with_memory_candidate_bound_v4(0.30).unwrap();
        c.paternal_architecture = c.paternal_architecture.with_memory_candidate_bound_v4(0.30).unwrap();
        c.set_episodic_capacity(256).unwrap();
    }

    let mut attention = std::collections::BTreeSet::new();
    let mut memory_grew = false;
    for seed in 1..=32 {
        let child = CreatureGenome::reproduce(&ext_a, &ext_b, seed).unwrap();
        child.validate_contract().unwrap();
        assert_n2048_protected_bounds(&child, true);
        let c = &child.brain.construction;
        memory_grew |= c.episodic_capacity().unwrap() > 256;
        attention.insert(c.maternal_architecture.attention_capacity());
        attention.insert(c.paternal_architecture.attention_capacity());
        ext_a = ext_b;
        ext_b = child;
        // Keep the stress test at full mutation even as reproduction genes change.
        ext_b.reproduction.mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
        ext_b.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
        ext_b.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
    }
    assert_eq!(attention, [1, 2].into());
    assert!(memory_grew);
}

#[test]
fn legacy_limits_allow_recovery_without_changing_chemistry_or_random_draws() {
    let mut ordinary = n2048_parent(3420);
    ordinary.reproduction.mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
    ordinary.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
    let mut older = ordinary.clone();
    older.brain.plasticity = ContinuousLocus::mean(0., 0.).unwrap();
    let c = &mut older.brain.construction;
    let mut a = serde_json::to_value(c.maternal_architecture).unwrap();
    a["attention_capacity"] = serde_json::json!(4);
    a["predictor_learning_rate"] = serde_json::json!(0.20);
    c.maternal_architecture = serde_json::from_value(a).unwrap();
    c.paternal_architecture = c.maternal_architecture;
    c.set_episodic_capacity(128).unwrap();
    let restored: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&older).unwrap()).unwrap();
    let unmutated = CreatureGenome::reproduce_with_mutation(&restored, &older, 12, false).unwrap();
    let arch = unmutated.brain.construction.maternal_architecture;
    assert_eq!(arch.attention_capacity(), 4);
    assert_eq!(arch.predictor_learning_rate(), 0.20);
    assert_eq!(unmutated.brain.plasticity.expressed().unwrap(), 0.);
    assert_eq!(unmutated.brain.construction.episodic_capacity().unwrap(), 128);
    // Both families must have the same set of optional loci to consume identical draws.
    ordinary.brain.construction.set_episodic_capacity(256).unwrap();
    let mut observed = std::collections::BTreeSet::new();
    let mut blocked = false;
    let mut recovering = false;
    for seed in 7120..7136 {
        let free = CreatureGenome::reproduce(&ordinary, &ordinary, seed).unwrap();
        let guarded = CreatureGenome::reproduce(&older, &older, seed).unwrap();
        assert_eq!(free.chemistry, guarded.chemistry);
        assert_eq!(free.development, guarded.development);
        assert_eq!(free.reproduction, guarded.reproduction);
        assert_eq!(free.predisposition, guarded.predisposition);
        assert_eq!(free.id, guarded.id);
        let c = &guarded.brain.construction;
        assert!(c.episodic_capacity().unwrap() >= 128);
        for a in [c.maternal_architecture, c.paternal_architecture] {
            observed.insert(a.attention_capacity());
            assert!(a.predictor_learning_rate() <= 0.20);
            blocked |= a.predictor_learning_rate() == 0.20;
            recovering |= a.predictor_learning_rate() < 0.20;
        }
    }
    assert_eq!(observed, [3, 4].into());
    assert!(blocked && recovering);
}

#[test]
fn smaller_brains_keep_their_existing_mutation_ranges() {
    for class in [BrainCapacityClass::N512_ID, BrainCapacityClass::N1024_ID] {
        let mut parent = CreatureGenome::early_mammal_founder(3501, foundation(10, 7, class)).unwrap();
        parent.brain.plasticity = ContinuousLocus::mean(0.10, 0.10).unwrap();
        parent.reproduction.mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
        parent.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1., 1.).unwrap();
        parent.reproduction.max_mutation_delta = ContinuousLocus::mean(0.10, 0.10).unwrap();
        let mut low = false;
        for seed in 1..=12 {
            let child = CreatureGenome::reproduce(&parent, &parent, seed).unwrap();
            low |= child.brain.plasticity.maternal < 0.10;
            assert!([20, 34].contains(&child.brain.construction.maternal_architecture.motor_head_width()));
        }
        assert!(low);
    }
}
