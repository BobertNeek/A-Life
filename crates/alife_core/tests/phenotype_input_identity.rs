use alife_core::{
    BrainCapacityClass, BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler,
    PhenotypeCompilerInputs, SensorProfile, Tick,
};

fn inputs_for(genome: BrainGenome) -> PhenotypeCompilerInputs {
    let capacity = BrainCapacityClass::n512();
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    PhenotypeCompilerInputs::try_new(
        genome,
        &capacity,
        development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap()
}

fn founder_inputs() -> PhenotypeCompilerInputs {
    inputs_for(BrainGenome::scaffold(96_001, BrainCapacityClass::N512_ID))
}

#[test]
fn each_innate_gene_binds_input_and_expressed_identity_without_changing_synapses() {
    let capacity = BrainCapacityClass::n512();
    let baseline_inputs = founder_inputs();
    let baseline = PhenotypeCompiler::compile_validated(&baseline_inputs, &capacity).unwrap();
    for field in ["reflex_strength", "food_attraction", "hazard_aversion"] {
        let mut genome_wire = serde_json::to_value(baseline_inputs.genome()).unwrap();
        genome_wire["innate_priority"][field] = serde_json::json!(0.1);
        let changed_inputs = inputs_for(serde_json::from_value(genome_wire).unwrap());
        let changed = PhenotypeCompiler::compile_validated(&changed_inputs, &capacity).unwrap();
        assert_ne!(
            baseline_inputs.canonical_digest(),
            changed_inputs.canonical_digest(),
            "{field} was omitted from input identity"
        );
        assert_ne!(baseline.phenotype_hash(), changed.phenotype_hash());
        assert_ne!(
            baseline.candidate_decoder().canonical_digest(),
            changed.candidate_decoder().canonical_digest()
        );
        assert_eq!(baseline.synapses(), changed.synapses());
    }
}
