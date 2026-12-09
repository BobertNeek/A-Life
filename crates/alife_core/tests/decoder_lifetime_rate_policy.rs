//! Opt-in lifetime decoder rates and compiler persistence.
use alife_core::{
    BrainCapacityClass, BrainGenome, BrainPhenotype, CandidateActionFamily as Family,
    CompiledSynapseKind, CriticalPeriod, DecoderHeadKind as Head,
    DecoderLifetimeRatePolicyV1 as Policy, DevelopmentState, NormalizedScalar, PhenotypeCompiler,
    PhenotypeCompilerInputs, SensorProfile, Tick,
};

fn inputs(genome: BrainGenome, boosted: bool) -> PhenotypeCompilerInputs {
    let capacity = BrainCapacityClass::production_for_id(genome.brain_class_id).unwrap();
    let mut development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    if boosted {
        development.open_critical_periods = genome
            .macro_connectome_masks
            .iter()
            .map(|row| CriticalPeriod {
                lobe: row.projection.source_lobe,
                opens_at: Tick::ZERO,
                closes_at: Tick(100),
                plasticity_bias: NormalizedScalar::new(1.0).unwrap(),
            })
            .collect();
    }
    PhenotypeCompilerInputs::try_new(
        genome,
        &capacity,
        development,
        SensorProfile::GroundedTerrainVisionV1,
    )
    .unwrap()
}

fn compile(inputs: &PhenotypeCompilerInputs) -> BrainPhenotype {
    PhenotypeCompiler::compile_validated(
        inputs,
        &BrainCapacityClass::production_for_id(inputs.genome().brain_class_id).unwrap(),
    )
    .unwrap()
}

fn configured(genome: &BrainGenome, policy: Policy) -> BrainGenome {
    genome
        .clone()
        .with_plasticity_parameters(
            genome
                .plasticity_parameters()
                .with_decoder_lifetime_rate_policy(Some(policy))
                .unwrap(),
        )
        .unwrap()
}

fn assert_same_wiring(left: &BrainPhenotype, right: &BrainPhenotype) {
    assert_eq!(left.projections(), right.projections());
    assert_eq!(left.synapses().len(), right.synapses().len());
    for (a, b) in left.synapses().iter().zip(right.synapses()) {
        assert_eq!(a.source(), b.source());
        assert_eq!(a.target(), b.target());
        assert_eq!(a.genetic_weight().to_bits(), b.genetic_weight().to_bits());
        assert_eq!(a.alpha().to_bits(), b.alpha().to_bits());
        assert_eq!(a.route_index(), b.route_index());
        assert_eq!(a.kind(), b.kind());
    }
}

#[test]
fn omitted_policy_preserves_genome_bytes_and_current_procedural_identity() {
    // Retain the unchanged genome wire contract; verify phenotype semantics below.
    let golden = [
        (
            1,
            "d238399cc2cd79d7d6980ffb360dfbd5f268bdbc2186c465face7413e60f024f",
        ),
        (
            2,
            "0564e1f1bcb16865754bf73608737e3bc0336edbe7e1bb9bb115a71df85d7836",
        ),
        (
            3,
            "3c854e88e4cf7d822efc9f7e79a9d0a447b7537b74f48f8685466c3c9ebdc699",
        ),
    ];
    for (capacity, (raw, genome_hash)) in BrainCapacityClass::production_classes()
        .into_iter()
        .zip(golden)
    {
        assert_eq!(capacity.id().raw(), raw);
        let genome = BrainGenome::scaffold(0xDEC0_0001, capacity.id());
        assert!(genome
            .plasticity_parameters()
            .decoder_lifetime_rate_policy()
            .is_none());
        let wire = serde_json::to_vec(&genome).unwrap();
        assert_eq!(blake3::hash(&wire).to_hex().as_str(), genome_hash);
        assert!(!String::from_utf8(wire.clone())
            .unwrap()
            .contains("decoder_lifetime_rate_policy"));
        let restored: BrainGenome = serde_json::from_slice(&wire).unwrap();
        assert_eq!(restored, genome);
        let compiler_inputs = inputs(restored, false);
        let phenotype = compile(&compiler_inputs);
        phenotype.validate_against(&capacity).unwrap();
        assert_eq!(
            phenotype.compiler_inputs_digest(),
            compiler_inputs.canonical_digest()
        );
        let roundtrip: BrainPhenotype =
            serde_json::from_slice(&serde_json::to_vec(&phenotype).unwrap()).unwrap();
        roundtrip.validate_against(&capacity).unwrap();
        assert_eq!(phenotype, roundtrip);
        let mut distance_lanes = 0;
        for synapse in phenotype.synapses() {
            if matches!(synapse.kind(), CompiledSynapseKind::Decoder(c) if c.head() == Head::ActionCandidate && c.input_lane() == 2)
            {
                assert!(synapse.genetic_weight() < 0.0);
                distance_lanes += 1;
            }
        }
        assert!(distance_lanes > 0);
        let changed = compile(&inputs(
            BrainGenome::scaffold(0xDEC0_0002, capacity.id()),
            false,
        ));
        assert_ne!(phenotype.phenotype_hash(), changed.phenotype_hash());
    }
}

#[test]
fn selected_families_scale_all_delta_rates_and_leave_every_other_synapse_unchanged() {
    let policy = Policy::default()
        .with_action_candidate_family_scale(Family::Contact, Some(0.0))
        .unwrap()
        .with_action_candidate_family_scale(Family::Approach, Some(0.25))
        .unwrap();
    let mut coverage = [0; 6]; // zero, reduced, recurrent, speech, memory, Other
    for capacity in BrainCapacityClass::production_classes() {
        let genome = BrainGenome::scaffold(0xDEC0_0002, capacity.id());
        let before_inputs = inputs(genome.clone(), false);
        let after_inputs = inputs(configured(&genome, policy), false);
        let before = compile(&before_inputs);
        let after = compile(&after_inputs);
        assert_same_wiring(&before, &after);
        assert_ne!(
            before_inputs.canonical_digest(),
            after_inputs.canonical_digest()
        );
        assert_ne!(
            before.plasticity_plan_digest(),
            after.plasticity_plan_digest()
        );
        assert_ne!(before.phenotype_hash(), after.phenotype_hash());
        assert_eq!(
            before.sleep_consolidation_plan(),
            after.sleep_consolidation_plan()
        );
        for (id, (a, b)) in before.synapses().iter().zip(after.synapses()).enumerate() {
            let left = before.plasticity_receptors()[usize::from(a.receptor_index())];
            let right = after.plasticity_receptors()[usize::from(b.receptor_index())];
            let scale = match a.kind() {
                CompiledSynapseKind::Decoder(c)
                    if c.head() == Head::ActionCandidate && c.family() == Family::Contact =>
                {
                    coverage[0] += 1;
                    0.0
                }
                CompiledSynapseKind::Decoder(c)
                    if c.head() == Head::ActionCandidate && c.family() == Family::Approach =>
                {
                    coverage[1] += 1;
                    0.25
                }
                CompiledSynapseKind::Recurrent => {
                    coverage[2] += 1;
                    1.0
                }
                CompiledSynapseKind::Decoder(c) if c.head() == Head::SpeechPayload => {
                    coverage[3] += 1;
                    1.0
                }
                CompiledSynapseKind::Decoder(c) if c.head() == Head::MemoryContext => {
                    coverage[4] += 1;
                    1.0
                }
                CompiledSynapseKind::Decoder(c)
                    if c.head() == Head::ActionCandidate && c.family() == Family::Other =>
                {
                    coverage[5] += 1;
                    1.0
                }
                _ => 1.0,
            };
            if scale == 1.0 {
                assert_eq!(left, right);
            } else {
                for (x, y) in [
                    (left.learning_rate(), right.learning_rate()),
                    (left.normalization_rate(), right.normalization_rate()),
                    (left.sleep_replay_rate(), right.sleep_replay_rate()),
                ] {
                    assert_eq!((x * scale).to_bits(), y.to_bits());
                }
                assert_eq!(left.eligibility_decay(), right.eligibility_decay());
                assert_eq!(left.fast_weight_bounds(), right.fast_weight_bounds());
                if scale == 0.0 {
                    assert!(!right.is_delta_enabled());
                    assert!(!after
                        .replay_capture_plan()
                        .global_synapse_ids()
                        .contains(&(id as u32)));
                } else {
                    assert_eq!(left.receptor_profile(), right.receptor_profile());
                }
            }
        }
    }
    assert!(
        coverage.into_iter().all(|count| count > 0),
        "missing coverage: {coverage:?}"
    );
}
