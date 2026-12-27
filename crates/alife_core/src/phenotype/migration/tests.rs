use super::*;
use crate::{BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick};

fn grow(inputs: &PhenotypeCompilerInputs) -> PhenotypeGrowthMigration {
    let p = PhenotypeCompiler::compile_validated(inputs, &BrainCapacityClass::n2048()).unwrap();
    let grown = PhenotypeGrowthMigration::compile_n2048_to_n4096(&p, inputs).unwrap();
    grown.phenotype.validate_against(&BrainCapacityClass::n4096_research()).unwrap();
    assert!(!grown.receipt.promoted);
    assert!(grown.receipt.language_codebook_preserved);
    assert_eq!(
        crate::NeuralReceptorPhenotype::compile(&p).unwrap(),
        crate::NeuralReceptorPhenotype::compile(&grown.phenotype).unwrap()
    );
    let mut reserved = vec![true; grown.phenotype.synapses().len()];
    let a = super::super::RecurrentExpression::for_brain(&p);
    let b = super::super::RecurrentExpression::for_brain(&grown.phenotype);
    for (i, s) in p.synapses().iter().enumerate() {
        let j = grown.receipt.source_to_target_synapses[i] as usize;
        assert!(std::mem::replace(&mut reserved[j], false));
        let t = &grown.phenotype.synapses()[j];
        assert_eq!(t.source(), grown.receipt.source_to_target_neurons[s.source() as usize]);
        assert_eq!(t.target(), grown.receipt.source_to_target_neurons[s.target() as usize]);
        assert_eq!(s.kind(), t.kind());
        assert_eq!(s.route_index(), t.route_index());
        assert_eq!(s.receptor_index(), t.receptor_index());
        assert_eq!(s.alpha().to_bits(), t.alpha().to_bits());
        assert_eq!(s.genetic_weight().to_bits(), t.genetic_weight().to_bits());
        assert_eq!(a.withdrawn(i), b.withdrawn(j));
    }
    assert_eq!(reserved.iter().filter(|&&v| v).count(), 32768);
    for (s, fresh) in grown.phenotype.synapses().iter().zip(reserved) {
        if fresh {
            assert_eq!(s.genetic_weight().to_bits(), 0);
            assert_eq!(s.alpha().to_bits(), 0);
            assert_eq!(s.receptor_index(), 0);
        }
    }
    grown
}

#[test]
fn r86_foundation_and_external_wiring_survive_growth() {
    let inputs: PhenotypeCompilerInputs =
        serde_json::from_str(include_str!("../../../../../assets/founders/standard-n2048-r86/compiler-inputs.json"))
            .unwrap();
    let wiring: crate::dendritic::InheritedNeuralWiring =
        serde_json::from_str(include_str!("../../../../../assets/founders/standard-n2048-r86/inherited-wiring.json"))
            .unwrap();
    let grown = grow(&inputs);
    let mapped = N4096ResearchLayoutV1::transport_wiring(
        &grown.receipt.source_to_target_neurons,
        &wiring.dendritic_branches,
        wiring.vnext_config,
        &wiring.vnext_sparse_edges,
    )
    .unwrap();
    assert_eq!(mapped.dendritic_branches.branches().len(), 512);
    assert_eq!(mapped.vnext_sparse_edges.len(), 18);
    assert_eq!(mapped.vnext_config.kv_write_gate_neuron, 3248);
    assert_eq!(mapped.vnext_config.kv_reset_gate_neuron, 3249);
    assert!(BrainCapacityClass::production_for_id(grown.phenotype.brain_class_id()).is_err());
    assert_eq!(grown.phenotype.cognitive_architecture().dendritic_branch_capacity(), 1024);
    assert_eq!(grown.phenotype.speech_decoder().unwrap().decoder_synapse_count(), 1024);
    let bytes = serde_json::to_vec(&grown).unwrap();
    assert_eq!(serde_json::from_slice::<PhenotypeGrowthMigration>(&bytes).unwrap(), grown);
}

#[test]
fn inherited_architecture_versions_preserve_memory_motor_grip_and_withdrawals() {
    let cap = BrainCapacityClass::n2048();
    for version in 1..=5 {
        let mut g = BrainGenome::scaffold(0x2048_4096, cap.id());
        let mut a = *g.cognitive_architecture();
        if version == 2 {
            a = a.with_independent_orientation_v2(2).unwrap();
        } else if version >= 3 {
            a = a.with_grounded_orientation_v3(3).unwrap();
        }
        if version >= 4 {
            a = a.with_memory_candidate_bound_v4(0.3125).unwrap();
        }
        if version == 5 {
            a = a.with_grip_proprioception_v5().unwrap();
        }
        g.neural_allocation.association = -2;
        g.neural_allocation.recurrent_edges = -7;
        g.neural_allocation.episodic_capacity = 512;
        g.inherited_wiring = Some(
            crate::dendritic::InheritedNeuralWiring {
                dendritic_branches: crate::DendriticBranchSet::new(vec![crate::DendriticBranch::new(
                    1987,
                    -0.25,
                    0.125,
                    vec![crate::DendriticInputRef::new(1744, 0.75).unwrap()],
                )
                .unwrap()])
                .unwrap(),
                vnext_config: crate::VNextNeuralConfig {
                    kv_write_gate_neuron: 903,
                    kv_reset_gate_neuron: 2014,
                    ..Default::default()
                },
                vnext_sparse_edges: vec![crate::dendritic::SparseNeuralEdge {
                    source: 288,
                    target: 1856,
                    route: 2,
                    weight: -3.25,
                }],
            }
            .into(),
        );
        let mut genome = g.with_cognitive_architecture(a).unwrap();
        let d = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let input =
            PhenotypeCompilerInputs::try_new(genome.clone(), &cap, d.clone(), SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let p = PhenotypeCompiler::compile_validated(&input, &cap).unwrap();
        let row = p
            .synapses()
            .iter()
            .find(|s| matches!(s.kind(), CompiledSynapseKind::Recurrent) && s.source() >= 256 && s.target() >= 256)
            .unwrap();
        let (source, target) = (row.source(), row.target());
        let lobe = p.lobe_layout().lobe_by_neuron_index(target).unwrap();
        let tile = crate::TileAddress::new(lobe.kind, (target - lobe.start) / 16);
        genome
            .alpha_mask
            .tile_overrides
            .push(crate::TileAlphaOverride { tile, alpha: NormalizedScalar::new(0.125).unwrap() });
        genome.alpha_mask.per_synapse_overrides.push(crate::SynapseAlphaOverride {
            synapse: crate::SynapseAddress::new(source, target),
            alpha: NormalizedScalar::new(0.25).unwrap(),
            exceptional_reason: "growth fixture".into(),
        });
        let expected_synapse = crate::SynapseAddress::new(
            N4096ResearchLayoutV1::neuron_anchors()[source as usize],
            N4096ResearchLayoutV1::neuron_anchors()[target as usize],
        );
        let inputs = PhenotypeCompilerInputs::try_new(genome, &cap, d, SensorProfile::GroundedObjectSlotsV1).unwrap();
        let grown = grow(&inputs);
        let target = grown.phenotype.cognitive_architecture();
        assert_eq!(target.schema_version(), version);
        assert_eq!(target.motor_layout_schema_version(), version.min(3));
        assert_eq!(target.grip_proprioception(), version == 5);
        assert_eq!(target.motor_head_count(), a.motor_head_count());
        assert_eq!(target.allocation(), inputs.genome().neural_allocation);
        let channel = grown.phenotype.candidate_decoder().memory_channel().unwrap();
        assert_eq!(channel.schema_version(), if version >= 4 { 2 } else { 1 });
        assert_eq!(channel.max_candidate_gain().to_bits(), a.memory_candidate_bound().to_bits());
        let wiring = target.inherited_wiring().unwrap();
        let map = &grown.receipt.source_to_target_neurons;
        assert_eq!(wiring.vnext_config.kv_write_gate_neuron, map[903]);
        assert_eq!(wiring.vnext_config.kv_reset_gate_neuron, map[2014]);
        assert_eq!(wiring.vnext_sparse_edges[0].source, map[288]);
        assert_eq!(wiring.vnext_sparse_edges[0].target, map[1856]);
        assert_eq!(wiring.dendritic_branches.branches()[0].target, map[1987]);
        assert_eq!(wiring.dendritic_branches.branches()[0].inputs[0].source, map[1744]);
        assert_eq!(grown.compiler_inputs.genome().alpha_mask.per_synapse_overrides[0].synapse, expected_synapse);
        assert_eq!(grown.compiler_inputs.genome().alpha_mask.tile_overrides[0].tile, tile);
    }
}

#[test]
fn swapped_and_forged_receipts_and_mismatched_inputs_fail_closed() {
    let cap = BrainCapacityClass::n2048();
    let make = |seed| {
        let genome = BrainGenome::scaffold(seed, cap.id());
        let d = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
        PhenotypeCompilerInputs::try_new(genome, &cap, d, SensorProfile::GroundedObjectSlotsV1).unwrap()
    };
    let inputs = make(123);
    let source = PhenotypeCompiler::compile_validated(&inputs, &cap).unwrap();
    assert!(PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &make(234)).is_err());
    let grown = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
    let reject = |tamper: fn(&mut PhenotypeGrowthReceipt)| {
        let mut bad = grown.receipt.clone();
        tamper(&mut bad);
        assert!(bad.validate_embedding(&source, &grown.phenotype).is_err());
    };
    reject(|r| r.source_to_target_neurons.swap(255, 256));
    reject(|r| r.source_to_target_synapses.swap(1, 2));
    reject(|r| r.source_to_target_synapses[0] = u32::MAX);
    reject(|r| r.source_to_target_synapses[1] = r.source_to_target_synapses[0]);
    reject(|r| r.source_to_target_synapses.truncate(32767));
    reject(|r| r.target_hash = r.source_hash);
    reject(|r| r.target_address_map_digest = r.source_address_map_digest);
    reject(|r| r.promoted = true);
}

#[test]
fn tier_specific_sparse_and_dendritic_limits_and_untyped_wire() {
    use crate::dendritic::*;
    for (n, rows, edges) in [(2048, 4096, 1024), (4096, 8192, 2048)] {
        assert_eq!(max_dendritic_branches(n), rows);
        assert_eq!(max_vnext_sparse_edges(n), edges);
        let branch = |i: usize| {
            DendriticBranch::new((i / 4) as u32, 0.125, 0.25, vec![DendriticInputRef::new(0, 0.5).unwrap()]).unwrap()
        };
        let mut list = (0..rows).map(branch).collect::<Vec<_>>();
        let set = DendriticBranchSet::new_for_neuron_count(n, list.clone()).unwrap();
        let bytes = serde_json::to_vec(&set).unwrap();
        let decoded: DendriticBranchSet = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, set);
        if n == 4096 {
            assert!(decoded.validate_for_neuron_count(2048).is_err());
            assert!(DendriticBranchSet::new(list.clone()).is_err());
        }
        list.push(branch(rows));
        assert!(DendriticBranchSet::new_for_neuron_count(n, list).is_err());
        assert!(DendriticBranchSet::new_for_neuron_count(n, vec![branch(0); 17]).is_err());
        let mut sparse = (0..=edges)
            .map(|i| SparseNeuralEdge { source: 0, target: i as u32 + 1, route: 0, weight: -0.25 })
            .collect::<Vec<_>>();
        assert!(validate_sparse_edges(n, &sparse).is_err());
        sparse.pop();
        validate_sparse_edges(n, &sparse).unwrap();
        if n == 4096 {
            assert!(validate_sparse_edges(2048, &sparse).is_err());
        }
    }
}

#[test]
fn disabled_gates_and_dormant_fields_are_still_addresses() {
    use crate::dendritic::*;
    let mut config = VNextNeuralConfig { kv_scratchpad_enabled: false, ..Default::default() };
    let map = N4096ResearchLayoutV1::neuron_anchors();
    let set = DendriticBranchSet::default();
    config.kv_write_gate_neuron = 2048;
    assert!(N4096ResearchLayoutV1::transport_wiring(&map, &set, config, &[]).is_err());
    config.kv_write_gate_neuron = 2047;
    config.kv_reset_gate_neuron = u32::MAX;
    assert!(N4096ResearchLayoutV1::transport_wiring(&map, &set, config, &[]).is_err());
    config.kv_reset_gate_neuron = 1601;
    let bad = DendriticBranchSet::new(vec![DendriticBranch::new(
        80,
        0.,
        1.,
        vec![DendriticInputRef::new(2048, 1.).unwrap()],
    )
    .unwrap()])
    .unwrap();
    assert!(N4096ResearchLayoutV1::transport_wiring(&map, &bad, config, &[]).is_err());
    let bad_edges = [SparseNeuralEdge { source: 0, target: 2048, route: 0, weight: 1. }];
    assert!(N4096ResearchLayoutV1::transport_wiring(&map, &set, config, &bad_edges).is_err());
    let mut shifted = map.clone();
    shifted[256] = 256;
    assert!(N4096ResearchLayoutV1::transport_wiring(&shifted, &set, config, &[]).is_err());
}

#[test]
fn neural_receptor_expression_is_invariant_under_growth_with_regional_allocation() {
    let cap = BrainCapacityClass::n2048();
    let base_genome = BrainGenome::scaffold(0x4096_A110, cap.id());
    let dev = DevelopmentState::new(base_genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    let base_inputs = PhenotypeCompilerInputs::try_new(
        base_genome.clone(),
        &cap,
        dev.clone(),
        SensorProfile::GroundedTerrainVisionV1,
    )
    .unwrap();
    let base_p = PhenotypeCompiler::compile_validated(&base_inputs, &cap).unwrap();
    let base_receptors = crate::NeuralReceptorPhenotype::compile(&base_p).unwrap();

    for (sensory, association, working_context) in [(-16, 16, -8), (0, -2, 1), (12, -5, 7), (-3, -4, -5)] {
        let mut genome = base_genome.clone();
        genome.neural_allocation.sensory = sensory;
        genome.neural_allocation.association = association;
        genome.neural_allocation.working_context = working_context;
        let inputs =
            PhenotypeCompilerInputs::try_new(genome, &cap, dev.clone(), SensorProfile::GroundedTerrainVisionV1)
                .unwrap();
        let p = PhenotypeCompiler::compile_validated(&inputs, &cap).unwrap();
        let grown = grow(&inputs);
        let old_expr = crate::NeuralReceptorPhenotype::compile(&p).unwrap();
        let new_expr = crate::NeuralReceptorPhenotype::compile(&grown.phenotype).unwrap();
        assert_ne!(old_expr, base_receptors);
        for (a, b) in old_expr.expression().iter().zip(new_expr.expression()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
