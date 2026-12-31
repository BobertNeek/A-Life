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

fn n2048_parent(seed: u64) -> CreatureGenome {
    CreatureGenome::early_mammal_founder(seed, foundation(10, 7, BrainCapacityClass::N2048_ID)).unwrap()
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

