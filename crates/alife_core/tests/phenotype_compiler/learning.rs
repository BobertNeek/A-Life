use alife_core::{
    BrainCapacityClass, BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler,
    SensorProfile, Tick,
};

fn compile(genome: &BrainGenome) -> alife_core::BrainPhenotype {
    let capacity = BrainCapacityClass::production_for_id(genome.brain_class_id).unwrap();
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    PhenotypeCompiler::compile(
        genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap()
}

#[test]
fn every_compiled_synapse_has_a_valid_receptor_and_replay_is_bounded() {
    for capacity in BrainCapacityClass::production_classes() {
        let phenotype = compile(&BrainGenome::scaffold(0xB002, capacity.id()));
        assert!(!phenotype.plasticity_receptors().is_empty());
        assert!(phenotype.synapses().iter().all(|synapse| {
            usize::from(synapse.receptor_index()) < phenotype.plasticity_receptors().len()
        }));
        let replay = phenotype.replay_capture_plan();
        replay.validate_against(&phenotype, &capacity).unwrap();
        assert!(replay
            .global_synapse_ids()
            .windows(2)
            .all(|pair| pair[0] < pair[1]));
        assert!(replay
            .global_synapse_ids()
            .iter()
            .all(|id| *id < phenotype.synapses().len() as u32));
        assert_eq!(
            phenotype.budgets().global.replay_capture_synapse_count,
            replay.global_synapse_ids().len() as u32
        );
        phenotype
            .sleep_consolidation_plan()
            .validate_contract()
            .unwrap();
    }
}

#[test]
fn every_genome_learning_lane_changes_the_compiled_plasticity_identity() {
    let baseline_genome = BrainGenome::scaffold(0xB003, BrainCapacityClass::N2048_ID);
    let baseline = compile(&baseline_genome);
    let mutations = [
        ("eligibility_decay", serde_json::json!(0.81)),
        ("base_learning_rate", serde_json::json!(0.02)),
        ("normalization_rate", serde_json::json!(0.003)),
        ("sleep_replay_rate", serde_json::json!(0.4)),
        (
            "receptor_profile",
            serde_json::json!([-0.2, 1.0, -1.0, 0.5, -0.2, 0.0, -0.5, 0.5]),
        ),
        ("fast_min", serde_json::json!(-3.0)),
        ("fast_max", serde_json::json!(3.0)),
        ("sleep_staging_rate", serde_json::json!(0.6)),
        ("sleep_weight_limit", serde_json::json!(5.0)),
        ("sleep_fast_decay_rate", serde_json::json!(0.4)),
    ];
    for (field, replacement) in mutations {
        let mut json = serde_json::to_value(&baseline_genome).unwrap();
        json["plasticity_parameters"][field] = replacement;
        let mutated: BrainGenome = serde_json::from_value(json).unwrap();
        let compiled = compile(&mutated);
        assert_ne!(
            compiled.plasticity_plan_digest(),
            baseline.plasticity_plan_digest(),
            "field={field}"
        );
        assert_ne!(
            compiled.phenotype_hash(),
            baseline.phenotype_hash(),
            "field={field}"
        );
    }
}
