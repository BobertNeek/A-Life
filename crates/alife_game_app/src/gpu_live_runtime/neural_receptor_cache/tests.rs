use super::*;
use crate::gpu_live_runtime::compile_gpu_birth_components;
use alife_core::{
    BrainScaleTier, NeuralReceptorActivation, NeuralReceptorClass, OrganismId, SensorProfile, Tick,
    BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
};

fn phenotype(tier: BrainScaleTier, seed: u64, tick: Tick) -> BrainPhenotype {
    compile_gpu_birth_components(
        seed,
        tier,
        OrganismId(1),
        tick,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap()
    .0
}

fn frame(tick: u64) -> NeuralReceptorFrame {
    use NeuralReceptorClass::*;
    NeuralReceptorFrame {
        schema_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
        source_chemistry_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
        source_tick: Tick(tick),
        activations: [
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
        ]
        .into_iter()
        .enumerate()
        .map(|(index, class)| NeuralReceptorActivation {
            class,
            signal: ((tick + index as u64) % 11) as f32 / 10.0,
        })
        .collect(),
    }
}

#[test]
fn cached_expression_matches_full_compile_for_promoted_brains_and_fresh_chemistry() {
    for tier in [
        BrainScaleTier::Nano512,
        BrainScaleTier::Small1024,
        BrainScaleTier::Standard2048,
    ] {
        let phenotype = phenotype(tier, 77_112, Tick::ZERO);
        let cached = ResidentNeuralReceptors::compile(&phenotype).unwrap();
        let mut previous = None;
        for tick in [0, 1, 7, 10, 1_000] {
            let frame = frame(tick);
            let expected = NeuralReceptorEffects::from_frame(
                &frame,
                &NeuralReceptorPhenotype::compile(&phenotype).unwrap(),
            )
            .unwrap();
            let actual = cached.effects_for(&phenotype, &frame).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual.source_tick, Tick(tick));
            if let Some(previous) = previous {
                assert_ne!(actual, previous);
            }
            previous = Some(actual);
        }
    }
}

#[test]
fn cache_rejects_another_valid_phenotype_and_is_rebuilt_on_replacement() {
    let first = phenotype(BrainScaleTier::Small1024, 77_112, Tick::ZERO);
    let second = phenotype(BrainScaleTier::Small1024, 88_112, Tick::ZERO);
    assert_ne!(first.phenotype_hash(), second.phenotype_hash());
    let cached = ResidentNeuralReceptors::compile(&first).unwrap();
    assert_eq!(
        cached.effects_for(&second, &frame(12)),
        Err(ScaffoldContractError::PhenotypeCompile)
    );
    assert_eq!(
        ResidentNeuralReceptors::compile(&second)
            .unwrap()
            .effects_for(&second, &frame(12))
            .unwrap(),
        NeuralReceptorEffects::from_frame(
            &frame(12),
            &NeuralReceptorPhenotype::compile(&second).unwrap()
        )
        .unwrap()
    );
}
