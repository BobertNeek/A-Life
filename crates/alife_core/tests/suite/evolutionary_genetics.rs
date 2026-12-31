//! Diploid inheritance, reproduction, and causal expression.

use alife_core::genome::{ActionCandidateCreditProfileV1, CognitiveArchitectureGenomeParameters};
use alife_core::{
    AlleleSide, BiochemistryState, BiologicalValueProfile, BodyEventDelta, BrainCapacityClass, BrainClassId,
    ChromosomeKind, ContinuousLocus, ContractError, CreatureGenome, CreaturePhenotype, FoundationGeneticIdentity,
    MutationRecord, PassiveBodyUpkeepPolicy, Tick, Validate, MAX_CROSSOVER_SEGMENTS,
};

fn foundation(fid: u64, fam: u64, class_id: BrainClassId) -> FoundationGeneticIdentity {
    FoundationGeneticIdentity::new(fid, 1, fam, class_id).unwrap()
}
fn early_mammal(seed: u64) -> CreatureGenome {
    CreatureGenome::early_mammal_founder(seed, foundation(10, 7, BrainCapacityClass::N512_ID)).unwrap()
}
fn max_mutation(g: &mut CreatureGenome) {
    g.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
    g.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
    g.reproduction.max_mutation_delta = ContinuousLocus::mean(0.25, 0.25).unwrap();
}

#[test]
fn seeded_reproduction_recombines_both_parents_with_and_without_mutation() {
    let (maternal, paternal, seed) = (early_mammal(0xE10_0101), early_mammal(0xE10_0102), 0xC0FF_EE01);
    let one = CreatureGenome::reproduce(&maternal, &paternal, seed).unwrap();
    let two = CreatureGenome::reproduce(&maternal, &paternal, seed).unwrap();
    assert_eq!(serde_json::to_vec(&one).unwrap(), serde_json::to_vec(&two).unwrap());
    assert!(one.provenance.ordinary_birth && !one.provenance.mutations.is_empty());
    let unmutated = CreatureGenome::reproduce_with_mutation(&maternal, &paternal, seed, false).unwrap();
    assert!(unmutated.provenance.mutations.is_empty());
    for child in [&one, &unmutated] {
        child.express().unwrap();
        assert_eq!(
            (&child.parent_genome_ids, child.provenance.conception_seed, child.provenance.recombination.len()),
            (&vec![maternal.id, paternal.id], seed, 6)
        );
        assert!(child.provenance.recombination.iter().all(|r| {
            (1..=MAX_CROSSOVER_SEGMENTS).contains(&r.maternal_segments)
                && (1..=MAX_CROSSOVER_SEGMENTS).contains(&r.paternal_segments)
        }));
    }
    assert!(one.provenance.mutations.iter().all(|r| match r {
        MutationRecord::Continuous { after, lower, upper, .. } => (lower..=upper).contains(&after),
        MutationRecord::Discrete { before, after, .. } => before != after,
        MutationRecord::GeneticWeight { before, after, .. } => before != after,
    }));
    one.validate_contract().unwrap();
}

#[test]
fn ordinary_reproduction_keeps_brain_class_bound_to_the_promoted_foundation() {
    let (mut maternal, mut paternal) = (early_mammal(0xE10_0251), early_mammal(0xE10_0252));
    for p in [&mut maternal, &mut paternal] {
        p.reproduction.discrete_mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
    }
    let offspring = CreatureGenome::reproduce(&maternal, &paternal, 0xC1A5_5001).unwrap();
    assert_eq!(offspring.brain.brain_class.maternal.value, offspring.foundation.brain_class_id);
    assert_eq!(offspring.brain.brain_class.paternal.value, offspring.foundation.brain_class_id);
    assert!(offspring
        .provenance
        .mutations
        .iter()
        .all(|r| !matches!(r, MutationRecord::Discrete { chromosome: ChromosomeKind::Brain, .. })));
}

#[test]
fn reproduction_rejects_incompatible_brain_classes_and_foundation_families() {
    let maternal = early_mammal(0xE10_0301);
    for bad in [
        CreatureGenome::early_mammal_founder(0xE10_0302, foundation(11, 7, BrainCapacityClass::N1024_ID)).unwrap(),
        CreatureGenome::early_mammal_founder(0xE10_0303, foundation(12, 99, BrainCapacityClass::N512_ID)).unwrap(),
    ] {
        assert_eq!(CreatureGenome::reproduce(&maternal, &bad, 9).unwrap_err(), ContractError::IncompatibleGeneticClass);
    }
}

#[test]
fn chromosome_traits_change_live_chemistry_without_replacing_the_graph() {
    let baseline = early_mammal(0xE10_6001);
    let before = baseline.express().unwrap();
    let graph = &before.chemistry.biochemical;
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
            assert!(
                after.chemistry.reproductive_threshold > before.chemistry.reproductive_threshold
                    && &after.chemistry.biochemical != graph
            );
        } else if index == 9 {
            let energy = |p: &CreaturePhenotype| {
                BiochemistryState::new_with_age(p, Tick(1800), Tick(1800))
                    .unwrap()
                    .advance_with_age(Tick(1812), Tick(1812), BodyEventDelta::zero(), p)
                    .unwrap()
                    .body
                    .energy
            };
            assert!(energy(&after) > energy(&before));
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
        PassiveBodyUpkeepPolicy::maximum_lifespan_ticks(&fast),
        PassiveBodyUpkeepPolicy::maximum_lifespan_ticks(&before)
    );
    assert_eq!(
        PassiveBodyUpkeepPolicy::reserve_horizon_ticks(&fast),
        PassiveBodyUpkeepPolicy::reserve_horizon_ticks(&before)
    );
}

#[test]
fn homologous_chemistry_and_brain_settings_recombine_and_survive_extreme_mutation() {
    let (mut mother, mut father) = (early_mammal(0xE10_6101), early_mammal(0xE10_6102));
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
    let architecture = CognitiveArchitectureGenomeParameters::try_new_v1(
        1, 4, 2, 16, 0.37, 4, 16, 16, 8, 2, 0.4, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3,
    )
    .unwrap();
    for p in [&mut mother, &mut father] {
        p.brain.construction.maternal_architecture = architecture;
        p.brain.construction.paternal_architecture = architecture;
        p.reproduction.mutation_rate = ContinuousLocus::mean(0.0, 0.0).unwrap();
        p.brain.construction.maternal_learning = p
            .brain
            .construction
            .maternal_learning
            .with_action_candidate_credit_profile(ActionCandidateCreditProfileV1::SignedConsequences)
            .unwrap();
        p.brain.construction.paternal_learning = p
            .brain
            .construction
            .paternal_learning
            .with_action_candidate_credit_profile(ActionCandidateCreditProfileV1::SignedChoiceReadouts)
            .unwrap();
    }
    let mut inherited_profiles = [false; 2];
    for seed in 7001..7017 {
        let child = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
        let prof =
            child.express().unwrap().brain_genome.plasticity_parameters().action_candidate_credit_profile().unwrap();
        inherited_profiles[usize::from(prof.raw() - 1)] = true;
    }
    assert_eq!(inherited_profiles, [true, true]);
    let expressed = CreatureGenome::reproduce(&mother, &father, 7001).unwrap().express().unwrap();
    assert_eq!(expressed.brain_genome.cognitive_architecture().predictor_learning_rate(), 0.37);
    assert!(
        (expressed.chemistry.biochemical.value_profile().energy
            - (0.8 + BiologicalValueProfile::default().energy) * 0.5)
            .abs()
            < 1e-6
    );
    for p in [&mut mother, &mut father] {
        max_mutation(p);
        p.development.critical_period_open = ContinuousLocus::mean(0.499, 0.499).unwrap();
        p.development.critical_period_close = ContinuousLocus::mean(0.501, 0.501).unwrap();
    }
    for seed in 1..=32 {
        let child = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
        child.validate_contract().unwrap();
        let exp = child.express().unwrap();
        assert!(child.provenance.mutations.iter().any(|m| matches!(m,
            MutationRecord::Continuous { chromosome: ChromosomeKind::Chemistry, locus_index, .. } if *locus_index >= 256)));
        let restored: CreatureGenome = serde_json::from_slice(&serde_json::to_vec(&child).unwrap()).unwrap();
        assert_eq!(restored.express().unwrap(), exp);
    }
}

fn assert_n2048_protected_bounds(child: &CreatureGenome, check_optional: bool) {
    let b = &child.brain;
    for (locus, floor) in [
        (b.sensory_lobe_ratio, 0.20_f32),
        (b.association_lobe_ratio, 0.26),
        (b.working_memory_ratio, 0.10),
        (b.connectivity_density, 0.45),
        (b.plasticity, 0.10),
        (b.receptor_sensitivity, 0.50),
    ] {
        assert!(locus.maternal >= floor && locus.paternal >= floor);
    }
    let c = &b.construction;
    for arch in [c.maternal_architecture, c.paternal_architecture] {
        assert!(arch.motor_head_width() >= 8 && arch.attention_capacity() <= 2 && arch.active_concept_limit() >= 16);
        assert!(arch.active_gap_limit() >= 4 && arch.predictor_capacity() >= 16);
        assert!((0.001..=0.05).contains(&arch.predictor_learning_rate()));
        assert!(arch.sleep_replay_rate() >= 0.05 && arch.sleep_consolidation_rate() >= 0.05);
        assert!(arch.attention_learning_rate() >= 0.001 && arch.concept_learning_rate() >= 0.001);
        assert!(arch.motor_learning_rate() >= 0.001 && arch.structural_learning_rate() >= 0.001);
        if check_optional {
            assert!(arch.memory_candidate_bound() >= 0.125);
        }
    }
    for learn in [c.maternal_learning, c.paternal_learning] {
        assert!(learn.eligibility_decay() >= 0.5 && (0.001..=0.03).contains(&learn.base_learning_rate()));
        assert!(learn.sleep_replay_rate() >= 0.05 && learn.sleep_staging_rate() >= 0.05);
    }
    if check_optional {
        let ep = c.episodic_capacity_log2.expect("explicit episodic_capacity_log2 should stay present");
        assert!(ep.maternal >= 8.0 && ep.paternal >= 8.0 && c.episodic_capacity().unwrap() >= 256);
    } else {
        assert!(c.episodic_capacity_log2.is_none());
    }
}

#[test]
fn n2048_spontaneous_mutations_protect_all_guarded_loci_and_stay_reachable() {
    let n2048 =
        |seed| CreatureGenome::early_mammal_founder(seed, foundation(10, 7, BrainCapacityClass::N2048_ID)).unwrap();
    let (mut ord_a, mut ord_b) = (n2048(3101), n2048(3102));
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
            assert!(expressed.plasticity_mask.hebbian_enabled && expressed.plasticity_mask.oja_enabled);
            let a = expressed.neural_allocation;
            assert!(
                a.sensory >= 0
                    && a.association >= 0
                    && a.working_context >= 0
                    && a.recurrent_edges >= 0
                    && a.episodic_capacity >= 256
            );
        }
        (ord_a, ord_b) = (child_a, child_b);
    }

    let (mut ext_a, mut ext_b) = (n2048(3201), n2048(3202));
    for p in [&mut ext_a, &mut ext_b] {
        max_mutation(p);
        let c = &mut p.brain.construction;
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
        max_mutation(&mut ext_b);
    }
    assert_eq!(attention, [1, 2].into());
    assert!(memory_grew);
}
