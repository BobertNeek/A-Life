//! Genetic interventions on the real fixed-slot upload and replay plans.
//! The hardware tests cover the corresponding shader execution.
use alife_core::{
    genome::CognitiveArchitectureGenomeParameters as Architecture,
    sleep::{BoundedReplayBatch, ReplayEligibilitySample, ReplaySynapseSpan},
    BrainCapacityClass, BrainGenome, BrainPhenotype, DendriticBranch, DendriticBranchSet, DendriticInputRef,
    DevelopmentState, LobeKind, NeuralAllocationV1, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick,
};
use alife_gpu_backend::{GpuDevelopmentalPlasticity, GpuLiveTopologyCheckpointV1, GpuV11CausalState, GpuV11SparseEdge};

fn build(architecture: Architecture, allocation: NeuralAllocationV1) -> BrainPhenotype {
    let capacity = BrainCapacityClass::n2048();
    let mut genome = BrainGenome::scaffold(211, capacity.id()).with_cognitive_architecture(architecture).unwrap();
    genome.neural_allocation = allocation;
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    PhenotypeCompiler::compile(&genome, &capacity, &dev, SensorProfile::GroundedTerrainVisionV1).unwrap()
}

fn architecture(branches: u16, width: u16, proposals: u16, edits: u8, gain: f32) -> Architecture {
    Architecture::try_new_v1(
        1,
        16,
        4,
        16,
        0.01,
        1,
        width,
        branches,
        proposals,
        edits,
        0.6,
        0.25 * gain,
        0.5 * gain,
        0.01 * gain,
        0.01 * gain,
        0.01 * gain,
        0.01 * gain,
    )
    .unwrap()
}

fn inherited(brain: &BrainPhenotype) -> GpuV11CausalState {
    let branches = DendriticBranchSet::new(
        (0..512)
            .map(|target| {
                DendriticBranch::new(target, 0.1, 0.25, vec![DendriticInputRef::new(55, 1.0).unwrap()]).unwrap()
            })
            .collect(),
    )
    .unwrap();
    let edges = vec![GpuV11SparseEdge { source: 1, target: 3, route: 18, weight: 0.125 }];
    GpuV11CausalState::from_germline(brain, branches, Default::default(), edges).unwrap()
}

#[test]
fn expression_recruits_regional_connections_preserves_foundation_and_recompiles_exactly() {
    let architecture = architecture(512, 8, 32, 1, 1.0);
    let original = build(architecture, Default::default());
    let inherited_original = inherited(&original);
    let saved =
        GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&original, inherited_original.checkpoint()).unwrap();
    for amount in [-16, 16] {
        for k in 0..5 {
            let mut allocation = NeuralAllocationV1::default();
            if k == 0 || k == 4 {
                allocation.sensory = amount;
            }
            if k == 1 || k == 4 {
                allocation.association = amount;
            }
            if k == 2 || k == 4 {
                allocation.working_context = amount;
            }
            if k == 3 || k == 4 {
                allocation.recurrent_edges = amount * 12;
            }
            let brain = build(architecture, allocation);
            let state = inherited(&brain);
            let total: u32 = brain.lobe_layout().iter_regions().map(|r| brain.functional_region_len(r.kind)).sum();
            assert_eq!(total, 2048);
            let reserve = |p: &BrainPhenotype| p.functional_region_len(LobeKind::FlexibleReserve) as i32;
            let transferred = i32::from(allocation.sensory + allocation.association + allocation.working_context);
            assert_eq!(reserve(&original) - reserve(&brain), transferred);
            let effects = |p: &BrainPhenotype| alife_core::NeuralReceptorPhenotype::compile(p).unwrap();
            assert_eq!(effects(&original) != effects(&brain), transferred != 0);
            let expression = alife_core::phenotype::RecurrentExpression::for_brain(&brain);
            let mut off = 0;
            for (i, synapse) in brain.synapses().iter().enumerate() {
                if expression.withdrawn(i) {
                    off += 1;
                    assert_eq!(synapse.receptor_index(), 0);
                }
                assert_eq!(synapse.genetic_weight(), original.synapses()[i].genetic_weight());
            }
            assert_eq!(state.dendritic_branches(), inherited_original.dendritic_branches());
            assert!(state.vnext_sparse_edges().contains(&inherited_original.vnext_sparse_edges()[0]));
            assert!(state.vnext_sparse_edges().len() > 1 || off > 0);
            assert_eq!(off > 0, amount < 0);
            if k < 3 && amount < 0 {
                let retired: std::collections::BTreeSet<_> = brain
                    .synapses()
                    .iter()
                    .enumerate()
                    .filter(|(id, _)| expression.withdrawn(*id))
                    .map(|(_, s)| s.source())
                    .collect();
                assert_eq!(retired.len(), 16, "every returned site must lose real outputs");
                for &source in &retired {
                    assert!(state.vnext_sparse_edges().iter().any(|edge| edge.source == source));
                }
            }
            if k < 3 && amount > 0 {
                let base = 1952 + k * 16;
                for relay in base..base + 16 {
                    assert!(state.vnext_sparse_edges().iter().any(|s| s.target == relay));
                    assert!(state.vnext_sparse_edges().iter().any(|s| s.source == relay));
                }
            }
            if k == 3 {
                assert_eq!(state.vnext_sparse_edges().len(), if amount > 0 { 193 } else { 1 });
                assert_eq!(off, if amount > 0 { 0 } else { 192 });
            }
            let restored = GpuV11CausalState::restore(state.checkpoint()).unwrap();
            assert_eq!(restored.checkpoint(), state.checkpoint());
            let rebound = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&brain, restored.checkpoint()).unwrap();
            assert_eq!(
                rebound.synapse_learning_metadata_words.as_chunks::<8>().0.iter().filter(|row| row[7] != 0).count(),
                off
            );
            assert_eq!(saved.genetic_weight_bits, rebound.genetic_weight_bits);
            assert_eq!(saved.source_indices, rebound.source_indices);
            assert_ne!(rebound.phenotype_hash, saved.phenotype_hash);
            let upload = alife_gpu_backend::GpuPhenotypeUpload::try_from(&brain).unwrap();
            let withdrawn_routes: std::collections::BTreeSet<u32> = brain
                .synapses()
                .iter()
                .enumerate()
                .filter(|(id, s)| {
                    matches!(s.kind(), alife_core::CompiledSynapseKind::Recurrent) && expression.withdrawn(*id)
                })
                .map(|(_, s)| u32::from(s.route_index()))
                .collect();
            for rm in &upload.route_metadata {
                assert_eq!(rm.reserved0, u32::from(withdrawn_routes.contains(&rm.route_index)));
                assert_eq!(rm.reserved1, 0);
            }
            let mut tampered = upload.clone();
            tampered.route_metadata[0].reserved0 ^= 1;
            assert!(tampered.validate_against(&brain).is_err());
        }
    }
}

#[test]
fn expression_waking_replay_and_staging_rates_reach_the_execution_parameters() {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(211, capacity.id());
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    let mut metadata = GpuDevelopmentalPlasticity::default();
    for gain in [0., 0.5, 1., 2.] {
        let brain = build(architecture(512, 8, 32, 1, gain), Default::default());
        metadata.update(&brain, &dev, genome.plasticity_parameters()).unwrap();
        for lobe in [LobeKind::PerceptualIntegration, LobeKind::MultimodalAssociation, LobeKind::ActionPlanning] {
            let route = brain
                .projections()
                .iter()
                .find(|p| p.source_lobe() == lobe || p.target_lobe() == lobe)
                .unwrap()
                .route_index();
            assert_eq!(metadata.effective_rate(0.005, Some(route), 1), 0.005 * gain);
            assert_eq!(metadata.effective_rate(0.125, Some(route), 2), 0.125 * gain * gain);
            assert_eq!(metadata.effective_rate(0., Some(route), 1), 0.);
        }
        assert_eq!(metadata.effective_rate(0.005, None, 1), 0.005 * gain);
        assert_eq!(brain.effective_sleep_staging_rate(), 0.5 * gain);
        let state = inherited(&brain);
        GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&brain, state.checkpoint()).unwrap();
    }
}

