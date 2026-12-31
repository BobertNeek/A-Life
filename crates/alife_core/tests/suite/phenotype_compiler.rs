//! Deterministic production phenotype compilation.
use crate::fx::{early_mammal_genome, ns};
use alife_core::*;

#[test]
fn production_classes_compile_nonempty_with_stable_hashes() {
    for cid in [BrainCapacityClass::N512_ID, BrainCapacityClass::N1024_ID, BrainCapacityClass::N2048_ID] {
        let cap = BrainCapacityClass::production_for_id(cid).unwrap();
        let g = BrainGenome::scaffold(41, cap.id());
        let dev = DevelopmentState::new(g.id, Tick::ZERO, ns(0.35));
        let one = PhenotypeCompiler::compile(&g, &cap, &dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
        let two = PhenotypeCompiler::compile(&g, &cap, &dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
        assert!(
            !one.projections().is_empty()
                && one.synapses().len() >= 128
                && one.phenotype_hash() == two.phenotype_hash()
        );
        assert_eq!(one.budgets().global.total_synapses as usize, one.synapses().len());
        assert!(one.budgets().global.total_synapses <= cap.execution().max_total_synapses());
    }
}

#[test]
fn maturation_compiles_the_immutable_two_three_four_microstep_schedule() {
    let cap = BrainCapacityClass::n512();
    let g = BrainGenome::scaffold(0x5ced_u64, cap.id());
    let hashes: Vec<_> = [(0.2_f32, 2_u8), (0.5, 3), (0.8, 4)]
        .into_iter()
        .map(|(m, expected)| {
            let dev = DevelopmentState::new(g.id, Tick::ZERO, ns(m));
            let one = PhenotypeCompiler::compile(&g, &cap, &dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
            let two = PhenotypeCompiler::compile(&g, &cap, &dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
            assert_eq!((one.microstep_count(), one.phenotype_hash(), &one), (expected, two.phenotype_hash(), &two));
            one.phenotype_hash()
        })
        .collect();
    assert!(hashes[0] != hashes[1] && hashes[1] != hashes[2] && hashes[0] != hashes[2]);
}

#[test]
fn creature_founders_and_offspring_compile_for_every_promoted_brain_class() {
    for (i, cid) in [BrainCapacityClass::N512_ID, BrainCapacityClass::N1024_ID, BrainCapacityClass::N2048_ID]
        .into_iter()
        .enumerate()
    {
        let m = early_mammal_genome(0xE10_0651 + i as u64 * 2, 10, 7, cid);
        let p = early_mammal_genome(0xE10_0652 + i as u64 * 2, 10, 7, cid);
        let child = CreatureGenome::reproduce(&m, &p, 0xE10_0660 + i as u64).unwrap();
        let cap = BrainCapacityClass::production_for_id(cid).unwrap();
        for g in [m, child] {
            let exp = g.express().unwrap();
            PhenotypeCompiler::compile(
                &exp.brain_genome,
                &cap,
                &exp.development_state_at(Tick(4_000)).unwrap(),
                SensorProfile::PrivilegedAffordanceV1,
            )
            .unwrap();
        }
    }
}
