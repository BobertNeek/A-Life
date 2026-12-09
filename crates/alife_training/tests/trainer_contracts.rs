use alife_core::{
    BrainCapacityClass, BrainGenome, DevelopmentState, FoundationWeightAsset, NormalizedScalar,
    PhenotypeCompiler, SensorProfile, Tick,
};
use alife_training::StageTrainableMask;

fn phenotype_and_foundation() -> (alife_core::BrainPhenotype, FoundationWeightAsset) {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0x7A11, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
    let foundation =
        FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
        &foundation,
    )
    .unwrap();
    (phenotype, foundation)
}

#[test]
fn stage_masks_are_exact_canonical_weight_masks() {
    let (phenotype, foundation) = phenotype_and_foundation();
    foundation.validate_against(&phenotype).unwrap();
    let chosen = 17_u32;
    let mask = StageTrainableMask::from_synapse_indices(&phenotype, &[chosen]).unwrap();
    assert_eq!(mask.len(), phenotype.synapses().len());
    assert_eq!(mask.trainable_count(), 1);
    assert!(mask.is_trainable(chosen as usize));
    assert!(!mask.is_trainable(chosen as usize + 1));
}
