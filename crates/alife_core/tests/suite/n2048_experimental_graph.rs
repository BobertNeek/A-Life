use alife_core::*;
use std::collections::{BTreeSet, VecDeque};

fn inputs() -> (BrainGenome, DevelopmentState) {
    let genome = BrainGenome::scaffold(0x2048_2026, BrainCapacityClass::N2048_ID);
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    (genome, development)
}
fn compile() -> (BrainPhenotype, PhenotypeCompilerInputs) {
    let (g, d) = inputs();
    PhenotypeCompiler::compile_n2048_experimental_graph(g, d, SensorProfile::GroundedObjectSlotsV1).unwrap()
}
fn distances(p: &BrainPhenotype, source: u32) -> Vec<usize> {
    let mut next = vec![vec![]; p.neuron_count() as usize];
    for s in p.synapses().iter().filter(|s| s.kind() == CompiledSynapseKind::Recurrent) {
        next[s.source() as usize].push(s.target() as usize);
    }
    let mut d = vec![usize::MAX; next.len()];
    let mut q = VecDeque::from([source as usize]);
    d[source as usize] = 0;
    while let Some(n) = q.pop_front() {
        for &t in &next[n] {
            if d[t] == usize::MAX {
                d[t] = d[n] + 1;
                q.push_back(t);
            }
        }
    }
    d
}
#[test]
fn experimental_native_graph_covers_grounded_inputs_and_exact_budgets() {
    for capacity in BrainCapacityClass::supported_classes() {
        let bytes = serde_json::to_vec(&capacity).unwrap();
        let decoded: BrainCapacityClass = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), bytes);
        assert_eq!(decoded.canonical_digest(), capacity.canonical_digest());
        let canonical = serde_json::to_value(capacity).unwrap();
        for (field, limit) in canonical["execution"].as_object().unwrap() {
            let mut forged = canonical.clone();
            forged["execution"][field] = (limit.as_u64().unwrap() ^ 1).into();
            assert!(serde_json::from_value::<BrainCapacityClass>(forged).is_err(), "{field}");
        }
    }
    let (p, _) = compile();
    assert_eq!(p.neuron_count(), 2048);
    assert_eq!(p.synapses().len(), 32768);
    assert_eq!(p.budgets().global.recurrent_synapses, 24576);
    assert_eq!(p.budgets().global.active_tiles, 137);
    // A future coordinate or plasticity recipe requires a new explicit identity.
    assert_eq!(
        *p.route_abi_digest().bytes(),
        [
            194, 126, 174, 19, 184, 147, 89, 23, 160, 235, 150, 20, 78, 203, 242, 36, 47, 204, 67, 61, 226, 110, 108,
            141, 0, 130, 47, 7, 66, 115, 31, 57
        ]
    );
    assert_eq!(
        *p.plasticity_abi_digest().bytes(),
        [
            219, 85, 37, 200, 67, 12, 4, 172, 192, 72, 84, 77, 159, 159, 108, 199, 186, 253, 189, 165, 132, 209, 71,
            16, 219, 111, 138, 2, 210, 187, 183, 157
        ]
    );
    assert_eq!(
        *p.persistent_address_map().digest().bytes(),
        [
            18, 99, 20, 233, 131, 146, 5, 162, 156, 201, 68, 111, 109, 46, 217, 7, 108, 122, 49, 113, 207, 4, 185, 113,
            62, 27, 59, 26, 84, 238, 247, 113
        ]
    );
    assert_eq!(p.lobe_layout(), &N2048FoundationLayoutV1::lobe_layout());
    for (projection, receipt) in p.projections().iter().zip(&p.budgets().routes) {
        let (start, len) = projection.synapse_range();
        let tiles: BTreeSet<_> = p.synapses()[start as usize..(start + len) as usize]
            .iter()
            .filter(|s| s.kind() == CompiledSynapseKind::Recurrent)
            .map(|s| (s.source() / 16, s.target() / 16))
            .collect();
        assert_eq!(tiles.len() as u32, projection.active_tile_count());
        assert_eq!(tiles.len() as u32, receipt.active_tiles);
    }
    let motor = p.lobe_layout().region(LobeKind::ActionPlanning).unwrap();
    for a in p.sensor_encoder().assignments() {
        let d = distances(&p, a.target_neuron());
        for m in motor.start..motor.start + motor.len {
            assert!(
                d[m as usize] <= 4,
                "{:?}:{} at {} cannot reach motor {} within four edges",
                a.source_group(),
                a.source_index(),
                a.target_neuron(),
                m
            );
        }
    }
    let core = p.lobe_layout().region(LobeKind::TemporalPredictive).unwrap().start;
    for lobe in [LobeKind::WorkingContextExecutive, LobeKind::MemoryInterface, LobeKind::MultimodalAssociation] {
        let target = p.lobe_layout().region(lobe).unwrap().start;
        assert!(distances(&p, core)[target as usize] <= 1);
        assert!(distances(&p, target)[core as usize] <= 1);
    }
}

#[test]
fn experimental_identity_roundtrips_but_never_admits_as_default_foundation() {
    let capacity = BrainCapacityClass::n2048();
    let (g, d) = inputs();
    let old = PhenotypeCompiler::compile(&g, &capacity, &d, SensorProfile::GroundedObjectSlotsV1).unwrap();
    let old_bytes = serde_json::to_vec(&old).unwrap();
    let (new, new_inputs) = compile();
    assert_ne!(old.phenotype_hash(), new.phenotype_hash());
    assert_ne!(old.route_abi_digest(), new.route_abi_digest());
    assert_ne!(old.plasticity_abi_digest(), new.plasticity_abi_digest());
    assert_ne!(old.persistent_address_map().digest(), new.persistent_address_map().digest());
    let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&new).unwrap();
    assert!(asset.is_n2048_experimental_graph());
    assert_ne!(asset.manifest().foundation_id(), FoundationId::N2048_V1);
    assert_ne!(asset.manifest().compatibility_family_id(), FoundationCompatibilityFamilyId::N2048_FOUNDATION);
    let bytes = asset.encode_canonical().unwrap();
    assert_eq!(FoundationWeightAsset::decode_canonical(&bytes).unwrap(), asset);
    assert!(FoundationAbiBinding::canonical_for_foundation_asset(&capacity, &asset).is_err());
    assert!(PhenotypeCompiler::compile_n2048_foundation_candidate(g.clone(), d.clone(), asset.clone()).is_err());
    assert!(PhenotypeCompiler::compile_from_foundation_asset(
        &g,
        &capacity,
        &d,
        SensorProfile::GroundedObjectSlotsV1,
        &asset
    )
    .is_err());
    // A candidate must replace the procedural weights without moving any addresses.
    let mut weights = asset.weights().to_vec();
    let changed = weights.iter().position(|w| *w != 0.0).unwrap();
    weights[changed] *= 0.5;
    let asset = FoundationWeightAsset::from_trained_weights(&new, weights, asset.manifest().training_stage()).unwrap();
    let (bound, bound_inputs) =
        PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(g.clone(), d.clone(), asset.clone())
            .unwrap();
    asset.validate_against(&bound).unwrap();
    assert_ne!(bound.synapses()[changed].genetic_weight(), new.synapses()[changed].genetic_weight());
    assert_eq!(bound.persistent_address_map(), new.persistent_address_map());
    assert_eq!(bound.route_abi_digest(), new.route_abi_digest());
    assert_eq!(bound.plasticity_abi_digest(), new.plasticity_abi_digest());
    assert_eq!(bound.recompute_phenotype_hash().unwrap(), bound.phenotype_hash());
    assert!(bound.synapses().iter().zip(asset.weights()).all(|(s, w)| s.genetic_weight().to_bits() == w.to_bits()));
    let round_inputs: PhenotypeCompilerInputs =
        serde_json::from_slice(&serde_json::to_vec(&bound_inputs).unwrap()).unwrap();
    assert_eq!(PhenotypeCompiler::compile_validated(&round_inputs, &capacity).unwrap(), bound);
    let round_p: BrainPhenotype = serde_json::from_slice(&serde_json::to_vec(&bound).unwrap()).unwrap();
    assert_eq!(round_p, bound);
    assert_eq!(PhenotypeCompiler::compile_validated(&new_inputs, &capacity).unwrap(), new);
    assert_eq!(
        serde_json::to_vec(
            &PhenotypeCompiler::compile(&g, &capacity, &d, SensorProfile::GroundedObjectSlotsV1).unwrap()
        )
        .unwrap(),
        old_bytes
    );
    let old_asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&old).unwrap();
    assert!(PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(g, d, old_asset).is_err());
}
