//! Deterministic production phenotype compilation.

use alife_core::{
    BrainCapacityClass, BrainClassId, BrainGenome, CreatureGenome, DevelopmentState,
    FoundationGeneticIdentity, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick,
};

fn compile(class_id: BrainClassId, seed: u64) -> alife_core::BrainPhenotype {
    let capacity = BrainCapacityClass::production_for_id(class_id).unwrap();
    let genome = BrainGenome::scaffold(seed, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap()
}

fn creature_for_class(seed: u64, class_id: BrainClassId) -> CreatureGenome {
    CreatureGenome::early_mammal_founder(
        seed,
        FoundationGeneticIdentity::new(10, 1, 7, class_id).unwrap(),
    )
    .unwrap()
}

#[test]
fn production_classes_compile_nonempty_with_stable_hashes() {
    for class_id in [
        BrainCapacityClass::N512_ID,
        BrainCapacityClass::N1024_ID,
        BrainCapacityClass::N2048_ID,
    ] {
        let one = compile(class_id, 41);
        let two = compile(class_id, 41);
        assert!(!one.projections().is_empty());
        assert!(one.synapses().len() >= 128);
        assert_eq!(one.phenotype_hash(), two.phenotype_hash());
        assert_eq!(
            one.budgets().global.total_synapses as usize,
            one.synapses().len()
        );
        assert!(
            one.budgets().global.total_synapses
                <= BrainCapacityClass::production_for_id(class_id)
                    .unwrap()
                    .execution()
                    .max_total_synapses()
        );
    }
}

#[test]
fn maturation_compiles_the_immutable_two_three_four_microstep_schedule() {
    let capacity = BrainCapacityClass::n512();
    let genome = BrainGenome::scaffold(0x5ced_u64, capacity.id());
    let mut hashes = Vec::new();
    for (maturation, expected) in [(0.2_f32, 2_u8), (0.5, 3), (0.8, 4)] {
        let development = DevelopmentState::new(
            genome.id,
            Tick::ZERO,
            NormalizedScalar::new(maturation).unwrap(),
        );
        let phenotype = PhenotypeCompiler::compile(
            &genome,
            &capacity,
            &development,
            SensorProfile::PrivilegedAffordanceV1,
        )
        .unwrap();
        let replay = PhenotypeCompiler::compile(
            &genome,
            &capacity,
            &development,
            SensorProfile::PrivilegedAffordanceV1,
        )
        .unwrap();
        assert_eq!(
            phenotype.microstep_count(),
            expected,
            "maturation={maturation}"
        );
        assert_eq!(phenotype.phenotype_hash(), replay.phenotype_hash());
        assert_eq!(phenotype, replay);
        hashes.push(phenotype.phenotype_hash());
    }
    assert_ne!(hashes[0], hashes[1]);
    assert_ne!(hashes[1], hashes[2]);
    assert_ne!(hashes[0], hashes[2]);
}

#[test]
fn creature_founders_and_offspring_compile_for_every_promoted_brain_class() {
    for (index, class_id) in [
        BrainCapacityClass::N512_ID,
        BrainCapacityClass::N1024_ID,
        BrainCapacityClass::N2048_ID,
    ]
    .into_iter()
    .enumerate()
    {
        let maternal = creature_for_class(0xE10_0651 + index as u64 * 2, class_id);
        let paternal = creature_for_class(0xE10_0652 + index as u64 * 2, class_id);
        let child =
            CreatureGenome::reproduce(&maternal, &paternal, 0xE10_0660 + index as u64).unwrap();
        for genome in [maternal, child] {
            let expressed = genome.express().unwrap();
            let capacity = BrainCapacityClass::production_for_id(class_id).unwrap();
            let development = expressed.development_state_at(Tick(4_000)).unwrap();
            PhenotypeCompiler::compile(
                &expressed.brain_genome,
                &capacity,
                &development,
                SensorProfile::PrivilegedAffordanceV1,
            )
            .unwrap();
        }
    }
}

#[path = "phenotype_compiler/capacity.rs"]
mod capacity;
#[path = "phenotype_compiler/causal_routing.rs"]
mod causal_routing;

#[path = "phenotype_compiler/learning.rs"]
mod learning;
#[path = "phenotype_compiler/plans_persistence.rs"]
mod plans_persistence;
