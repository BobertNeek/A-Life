use super::*;
use crate::gpu_live_runtime::compile_gpu_birth_components;
use alife_core::{
    BrainScaleTier, NeuralReceptorActivation, NeuralReceptorClass, OrganismId, SensorProfile, Tick,
    BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
};

fn phenotype(tier: BrainScaleTier, seed: u64) -> BrainPhenotype {
    compile_gpu_birth_components(seed, tier, OrganismId(1), Tick::ZERO, SensorProfile::GroundedObjectSlotsV1).unwrap().0
}

fn frame(tick: u64) -> NeuralReceptorFrame {
    use NeuralReceptorClass::*;
    let classes = [
        InteroceptiveInput,
        RegionalExcitability,
        ProjectionGain,
        LocalThreshold,
        AttentionGate,
        PlasticityAppetitive,
        PlasticityAversive,
        StructuralGrowth,
        Sleep,
        Consolidation,
    ];
    NeuralReceptorFrame {
        schema_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
        source_chemistry_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
        source_tick: Tick(tick),
        activations: classes
            .into_iter()
            .enumerate()
            .map(|(i, class)| NeuralReceptorActivation { class, signal: ((tick + i as u64) % 11) as f32 / 10.0 })
            .collect(),
    }
}

#[test]
fn cached_expression_tracks_chemistry_and_requires_recompilation_for_a_new_phenotype() {
    for tier in [BrainScaleTier::Nano512, BrainScaleTier::Small1024, BrainScaleTier::Standard2048] {
        let pheno = phenotype(tier, 77_112);
        let cached = ResidentNeuralReceptors::compile(&pheno).unwrap();
        let full = NeuralReceptorPhenotype::compile(&pheno).unwrap();
        let mut previous = None;
        for tick in [0, 1, 7, 10, 1_000] {
            let f = frame(tick);
            let actual = cached.effects_for(&pheno, &f).unwrap();
            assert_eq!(actual, NeuralReceptorEffects::from_frame(&f, &full).unwrap());
            assert_eq!(actual.source_tick, Tick(tick));
            if let Some(prev) = previous {
                assert_ne!(actual, prev);
            }
            previous = Some(actual);
        }
        if tier == BrainScaleTier::Small1024 {
            let second = phenotype(tier, 88_112);
            assert_ne!(pheno.phenotype_hash(), second.phenotype_hash());
            let f = frame(12);
            assert_eq!(cached.effects_for(&second, &f), Err(ScaffoldContractError::PhenotypeCompile));
            assert_eq!(
                ResidentNeuralReceptors::compile(&second).unwrap().effects_for(&second, &f).unwrap(),
                NeuralReceptorEffects::from_frame(&f, &NeuralReceptorPhenotype::compile(&second).unwrap()).unwrap()
            );
        }
    }
}
