//! Diploid inheritance, reproduction, and causal expression.

use alife_core::{
    BrainCapacityClass, ChromosomeKind, ContinuousLocus, CreatureGenome, FoundationGeneticIdentity,
    MutationRecord, ScaffoldContractError, Tick, Validate, MAX_CROSSOVER_SEGMENTS,
};

fn foundation(
    foundation_id: u64,
    family_id: u64,
    class_id: alife_core::BrainClassId,
) -> FoundationGeneticIdentity {
    FoundationGeneticIdentity::new(foundation_id, 1, family_id, class_id).unwrap()
}

fn early_mammal(seed: u64) -> CreatureGenome {
    CreatureGenome::early_mammal_founder(seed, foundation(10, 7, BrainCapacityClass::N512_ID))
        .unwrap()
}

#[test]
fn mutation_free_conception_still_recombines_both_parents() {
    let mother = early_mammal(0xE10_0101);
    let father = early_mammal(0xE10_0102);
    let seed = 0xC0FF_EE01;
    let child = CreatureGenome::reproduce_with_mutation(&mother, &father, seed, false).unwrap();
    child.express().unwrap();
    assert!(child.provenance.mutations.is_empty());
    assert_eq!(child.parent_genome_ids, vec![mother.id, father.id]);
    assert_eq!(child.provenance.recombination.len(), 6);
    assert!(child
        .provenance
        .recombination
        .iter()
        .all(|r| { r.maternal_segments > 0 && r.paternal_segments > 0 }));
    let ordinary = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
    assert!(!ordinary.provenance.mutations.is_empty());
}

#[test]
fn seeded_reproduction_is_byte_deterministic_bounded_and_records_both_parents() {
    let maternal = early_mammal(0xE10_0101);
    let paternal = early_mammal(0xE10_0102);

    let one = CreatureGenome::reproduce(&maternal, &paternal, 0xC0FF_EE01).unwrap();
    let two = CreatureGenome::reproduce(&maternal, &paternal, 0xC0FF_EE01).unwrap();

    assert_eq!(
        serde_json::to_vec(&one).unwrap(),
        serde_json::to_vec(&two).unwrap()
    );
    assert_eq!(one.parent_genome_ids, vec![maternal.id, paternal.id]);
    assert!(one.provenance.ordinary_birth);
    assert_eq!(one.provenance.conception_seed, 0xC0FF_EE01);
    assert_eq!(one.provenance.recombination.len(), 6);
    assert!(one.provenance.recombination.iter().all(|record| {
        record.maternal_segments <= MAX_CROSSOVER_SEGMENTS
            && record.paternal_segments <= MAX_CROSSOVER_SEGMENTS
            && record.maternal_segments > 0
            && record.paternal_segments > 0
    }));
    assert!(one.provenance.mutations.iter().all(|record| match record {
        MutationRecord::Continuous {
            after,
            lower,
            upper,
            ..
        } => (lower..=upper).contains(&after),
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
    assert_eq!(
        offspring.brain.brain_class.maternal.value,
        offspring.foundation.brain_class_id
    );
    assert_eq!(
        offspring.brain.brain_class.paternal.value,
        offspring.foundation.brain_class_id
    );
    assert!(offspring.provenance.mutations.iter().all(|record| {
        !matches!(
            record,
            MutationRecord::Discrete {
                chromosome: ChromosomeKind::Brain,
                ..
            }
        )
    }));
}

#[test]
fn reproduction_rejects_incompatible_brain_classes_and_foundation_families() {
    let maternal = early_mammal(0xE10_0301);
    let different_class = CreatureGenome::early_mammal_founder(
        0xE10_0302,
        foundation(11, 7, BrainCapacityClass::N1024_ID),
    )
    .unwrap();
    assert_eq!(
        CreatureGenome::reproduce(&maternal, &different_class, 9).unwrap_err(),
        ScaffoldContractError::IncompatibleGeneticClass
    );

    let different_family = CreatureGenome::early_mammal_founder(
        0xE10_0303,
        foundation(12, 99, BrainCapacityClass::N512_ID),
    )
    .unwrap();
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
    assert_ne!(
        brain_variant.express().unwrap().brain_genome,
        expected.brain_genome
    );

    let mut chemistry_variant = baseline.clone();
    chemistry_variant.chemistry.reward_sensitivity = ContinuousLocus::mean(0.82, 0.88).unwrap();
    assert_ne!(
        chemistry_variant.express().unwrap().chemistry,
        expected.chemistry
    );

    let mut development_variant = baseline.clone();
    development_variant.development.maturation_rate = ContinuousLocus::mean(0.75, 0.79).unwrap();
    assert_ne!(
        development_variant.express().unwrap().development,
        expected.development
    );

    let mut reproduction_variant = baseline.clone();
    reproduction_variant.reproduction.fertility = ContinuousLocus::mean(0.84, 0.90).unwrap();
    assert_ne!(
        reproduction_variant.express().unwrap().reproduction,
        expected.reproduction
    );

    let mut predisposition_variant = baseline;
    predisposition_variant.predisposition.social_attention =
        ContinuousLocus::mean(0.82, 0.90).unwrap();
    assert_ne!(
        predisposition_variant.express().unwrap().predisposition,
        expected.predisposition
    );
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
                after
                    .brain_genome
                    .cognitive_architecture()
                    .sleep_trigger_threshold()
                    > before
                        .brain_genome
                        .cognitive_architecture()
                        .sleep_trigger_threshold()
            );
            assert_eq!(
                after
                    .brain_genome
                    .developmental_schedule
                    .sleep_pressure_maturation_gate,
                before
                    .brain_genome
                    .developmental_schedule
                    .sleep_pressure_maturation_gate
            );
        } else if index == 8 {
            assert!(
                after.chemistry.reproductive_threshold > before.chemistry.reproductive_threshold
            );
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
            assert_ne!(
                &after.chemistry.biochemical, graph,
                "unwired chemistry trait {index}"
            );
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
        assert_ne!(
            &variant.express().unwrap().chemistry.biochemical,
            graph,
            "unwired temperament trait {index}"
        );
    }
    let mut fast = baseline.clone();
    fast.development.maturation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
    let fast = fast.express().unwrap();
    assert_ne!(
        fast.development.maturation_duration_ticks,
        before.development.maturation_duration_ticks
    );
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
                parent.chemistry.graph = parent
                    .chemistry
                    .graph
                    .clone()
                    .with_emitter_gain(side, i, dose)
                    .unwrap();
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
        assert!(
            (old.decay_retention - new.decay_retention).abs()
                <= 0.25 * loss.max(1e-5) + f32::EPSILON
        );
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
    let profile = BiologicalValueProfile {
        energy: 0.8,
        ..BiologicalValueProfile::default()
    };
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        mother.chemistry.graph = mother
            .chemistry
            .graph
            .clone()
            .with_value_profile(side, profile)
            .unwrap();
        father.chemistry.graph = father
            .chemistry
            .graph
            .clone()
            .with_reaction_rate(side, 0, 0.9)
            .unwrap();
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
            .with_action_candidate_credit_profile(
                ActionCandidateCreditProfileV1::SignedConsequences,
            )
            .unwrap();
        parent.brain.construction.paternal_learning = parent
            .brain
            .construction
            .paternal_learning
            .with_action_candidate_credit_profile(
                ActionCandidateCreditProfileV1::SignedChoiceReadouts,
            )
            .unwrap();
    }
    let mut inherited_profiles = [false; 2];
    for seed in 7001..7017 {
        let child = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
        let profile = child
            .express()
            .unwrap()
            .brain_genome
            .plasticity_parameters()
            .action_candidate_credit_profile()
            .unwrap();
        inherited_profiles[usize::from(profile.raw() - 1)] = true;
    }
    assert_eq!(inherited_profiles, [true, true]);
    let child = CreatureGenome::reproduce(&mother, &father, 7001).unwrap();
    let expressed = child.express().unwrap();
    assert_eq!(
        expressed
            .brain_genome
            .cognitive_architecture()
            .predictor_learning_rate(),
        0.37
    );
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
        let restored: CreatureGenome =
            serde_json::from_slice(&serde_json::to_vec(&child).unwrap()).unwrap();
        assert_eq!(restored.express().unwrap(), child.express().unwrap());
    }
}

#[test]
fn reproductive_threshold_and_temperature_tolerance_modulate_chemistry_symmetrically_and_roundtrip()
{
    use alife_core::{
        BiochemistryState, BodyEventDelta, N2048ExperimentalGraphV1, SensorChannelKind,
        SensorProfile,
    };

    let baseline_genome = early_mammal(0xE10_7001);
    let baseline = baseline_genome.express().unwrap();

    // Baseline founder keeps N2048 Interoception receptor_count == 16 and anchored digest intact.
    let n2048_founder = CreatureGenome::early_mammal_founder(
        0xE10_7002,
        foundation(20, 7, BrainCapacityClass::N2048_ID),
    )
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

    assert_ne!(
        low_repro.chemistry.biochemical,
        baseline.chemistry.biochemical
    );
    assert_ne!(
        high_repro.chemistry.biochemical,
        baseline.chemistry.biochemical
    );

    let adult_tick = Tick(4_080);
    let mild_mating = BodyEventDelta {
        mating_opportunity: 0.45,
        ..BodyEventDelta::zero()
    };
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
            .advance(
                Tick(tick),
                BodyEventDelta {
                    mating_opportunity: 1.0,
                    ..BodyEventDelta::zero()
                },
                &high_repro,
            )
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

    assert_ne!(
        sensitive.chemistry.biochemical,
        baseline.chemistry.biochemical
    );
    assert_ne!(hardy.chemistry.biochemical, baseline.chemistry.biochemical);

    let thermal_step = |p: &alife_core::CreaturePhenotype| {
        let mut state = BiochemistryState::new(p, Tick(4_070)).unwrap();
        for tick in 4_071..=4_080 {
            state = state
                .advance(
                    Tick(tick),
                    BodyEventDelta {
                        temperature_stress: 0.04,
                        ..BodyEventDelta::zero()
                    },
                    p,
                )
                .unwrap();
        }
        (
            state.homeostasis.drives.temperature_stress,
            state.homeostasis.hormones.cortisol,
        )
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
    let after_step = bio
        .advance(Tick(4_081), BodyEventDelta::zero(), &hardy)
        .unwrap();
    for (genome, state) in [
        (&low_repro_genome, high_state),
        (&hardy_genome, bio),
        (&sensitive_genome, after_step),
    ] {
        let restored_genome: CreatureGenome =
            serde_json::from_slice(&serde_json::to_vec(genome).unwrap()).unwrap();
        assert_eq!(
            restored_genome.express().unwrap(),
            genome.express().unwrap()
        );
        let restored_bio: BiochemistryState =
            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(restored_bio, state);
    }
}
