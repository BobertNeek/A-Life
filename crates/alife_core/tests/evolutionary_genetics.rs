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
