use alife_core::*;

fn compiled(layout: u16, bound: Option<f32>) -> (BrainGenome, BrainPhenotype) {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(2242, capacity.id());
    let mut architecture = *genome.cognitive_architecture();
    architecture = match layout {
        1 => architecture,
        2 => architecture.with_independent_orientation_v2(2).unwrap(),
        3 => architecture.with_grounded_orientation_v3(3).unwrap(),
        _ => unreachable!(),
    };
    if let Some(bound) = bound {
        architecture = architecture.with_memory_candidate_bound_v4(bound).unwrap();
    }
    let genome = genome.with_cognitive_architecture(architecture).unwrap();
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
    let phenotype = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    (genome, phenotype)
}

#[test]
fn bound_is_compiled_without_rewiring_or_changing_motor_layout() {
    for layout in 1..=3 {
        let (_, old) = compiled(layout, None);
        let (_, new) = compiled(layout, Some(1.0));
        let channel = new.candidate_decoder().memory_channel().unwrap();
        assert_eq!(channel.schema_version(), 2);
        assert_eq!(channel.max_candidate_gain(), 1.0);
        assert_eq!(
            old.candidate_decoder()
                .memory_channel()
                .unwrap()
                .schema_version(),
            1
        );
        assert_eq!(old.synapses(), new.synapses());
        assert_eq!(old.neuron_dynamics(), new.neuron_dynamics());
        assert_eq!(old.sensor_encoder(), new.sensor_encoder());
        assert_eq!(
            old.candidate_decoder()
                .factorized_motor_channels(&old)
                .unwrap(),
            new.candidate_decoder()
                .factorized_motor_channels(&new)
                .unwrap()
        );
        assert_eq!(
            old.cognitive_architecture()
                .grounded_orientation_repertoire(),
            new.cognitive_architecture()
                .grounded_orientation_repertoire()
        );
        assert_ne!(old.phenotype_hash(), new.phenotype_hash());
    }
}
