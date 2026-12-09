//! Birth-prior revision and exact legacy recompilation, independent of vision.
use alife_core::*;

fn digest<T: serde::Serialize>(value: &T) -> String {
    blake3::hash(&serde_json::to_vec(value).unwrap())
        .to_hex()
        .to_string()
}

#[test]
fn legacy_inputs_recompile_to_prechange_golden_phenotype_bytes() {
    // Captured before this revision from main 05c25089bd586ffa88516ae2d35f4820ddb0ab65,
    // N1024 early-mammal seed96001 at full maturity. Keep the actual persisted
    // inputs, not a current-compiler-generated imitation of the legacy fixture.
    let bytes = include_bytes!("fixtures/legacy_distance_inputs.json");
    let old: PhenotypeCompilerInputs = serde_json::from_slice(bytes).unwrap();
    assert_eq!(old.genome().procedural_distance_gain, 1.0);
    assert_eq!(serde_json::to_vec(&old).unwrap(), bytes);
    assert_eq!(
        digest(&old),
        "beda33aab386969681204f3bae4df340968866987ba6b6a0441343c1774c6c0b"
    );
    let phenotype =
        PhenotypeCompiler::compile_validated(&old, &BrainCapacityClass::n1024()).unwrap();
    assert_eq!(
        phenotype.phenotype_hash(),
        PhenotypeHash([
            9859142718175891090,
            10415550312981859185,
            336908772012686224,
            12860956408481087365,
        ])
    );
    assert_eq!(
        digest(&phenotype),
        "709826f5837e2ec2691cb9627423f32e70736848e6d09e4b9ec761c42b3368c4"
    );
}

#[test]
fn exact_foundation_weights_are_not_recalibrated_by_birth_gain() {
    let capacity = BrainCapacityClass::n2048();
    let mut genome = BrainGenome::scaffold(96001, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    let baseline = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedTerrainVisionV1,
    )
    .unwrap();
    let mut weights: Vec<_> = baseline
        .synapses()
        .iter()
        .map(|s| s.genetic_weight())
        .collect();
    let distance = baseline.synapses().iter().position(|s| matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::ActionCandidate && c.input_lane() == 2)).unwrap();
    weights[distance] = 0.625; // A learned signed choice must survive, not receive a birth prior.
    let asset = FoundationWeightAsset::from_trained_weights(
        &baseline,
        weights.clone(),
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let bytes = asset.encode_canonical().unwrap();
    let mut identities = Vec::new();
    for gain in [1.0, 6.0] {
        genome.procedural_distance_gain = gain;
        let (compiled, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(
            genome.clone(),
            development.clone(),
            asset.clone(),
        )
        .unwrap();
        assert_eq!(compiled.synapses().len(), weights.len());
        assert!(compiled
            .synapses()
            .iter()
            .zip(&weights)
            .all(|(s, w)| s.genetic_weight().to_bits() == w.to_bits()));
        let restored: PhenotypeCompilerInputs =
            serde_json::from_slice(&serde_json::to_vec(&inputs).unwrap()).unwrap();
        assert_eq!(
            PhenotypeCompiler::compile_validated(&restored, &capacity).unwrap(),
            compiled
        );
        identities.push(compiled.phenotype_hash());
    }
    assert_ne!(identities[0], identities[1]); // Explicit provenance remains distinguishable.
    assert_eq!(asset.encode_canonical().unwrap(), bytes);
}
