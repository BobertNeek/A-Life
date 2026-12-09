use serde::{de::DeserializeOwned, Serialize};

use alife_core::{
    BrainClassSpec, BrainGenome, BrainScaleTier, EffectiveWeightSample, LifetimeConsolidationDelta,
    NormalizedScalar, SchemaVersions, Validate, WEffective, WeightLayerKind, WeightSplitContract,
};

fn assert_serde<T: Serialize + DeserializeOwned>() {}

#[test]
fn default_genome_is_schema_versioned_deterministic_and_non_lamarckian() {
    assert_serde::<BrainGenome>();

    let brain_class_id = BrainScaleTier::Small1024.default_class_id();
    let first = BrainGenome::scaffold(7, brain_class_id);
    let second = BrainGenome::scaffold(7, brain_class_id);

    assert_eq!(first, second);
    assert_eq!(first.schema_version, SchemaVersions::CURRENT.genome.raw());
    assert_eq!(first.species_seed, 7);
    assert_eq!(first.genetic_prior_seed, first.seeds.genetic_prior_seed);
    assert!(!first.inheritance.lamarckian_weights_enabled);
    assert!(!first.inheritance.inherit_lifetime_consolidation);
    assert!(first.validate_contract().is_ok());
}

#[test]
fn weight_split_consolidation_does_not_mutate_genetic_fixed() {
    let class = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let mut split = WeightSplitContract::for_brain_class(
        class.id,
        class.max_active_synapses,
        class.max_active_microtiles,
        123,
    )
    .unwrap();
    let genetic_before = split.genetic_fixed.clone();

    split
        .consolidate_lifetime(LifetimeConsolidationDelta {
            consolidated_synapses: 12,
            l2_norm_delta: 0.75,
        })
        .unwrap();

    assert_eq!(split.genetic_fixed, genetic_before);
    assert!(!split.genetic_fixed.mutable_during_lifetime());
    assert_eq!(split.lifetime_consolidated.consolidation_events, 1);
    assert_eq!(
        split.h_operational.descriptor.layer,
        WeightLayerKind::HOperational
    );
    assert_eq!(split.h_shadow.descriptor.layer, WeightLayerKind::HShadow);

    let effective = WEffective::from_components(EffectiveWeightSample {
        genetic_fixed: 0.25,
        lifetime_consolidated: -0.10,
        alpha: NormalizedScalar::new(0.5).unwrap(),
        h_operational: 0.20,
    })
    .unwrap();
    assert!((effective.value - 0.25).abs() < f32::EPSILON);
}
