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
fn expression_uses_the_extra_branch_capacity_and_lateral_motor_units() {
    for width in [1, 8, 16, 224] {
        let brain = build(architecture(619, width, 32, 1, 1.0), Default::default());
        let state = inherited(&brain);
        let plan = alife_core::phenotype::RecurrentExpression::for_brain(&brain);
        let sites = alife_core::phenotype::RecurrentExpression::planning_sites(brain.synapses());
        let retired: std::collections::BTreeSet<_> =
            brain.synapses().iter().enumerate().filter(|(i, _)| plan.withdrawn(*i)).map(|(_, s)| s.target()).collect();
        assert_eq!(retired.len(), usize::from(8_u16.saturating_sub(width)));
        let added = state.vnext_sparse_edges(); // The inherited 1 -> 3 edge is outside the motor area.
        let motor = brain.lobe_layout().region(LobeKind::ActionPlanning).unwrap();
        assert_eq!(
            added.iter().filter(|e| motor.contains_neuron(e.source)).count(),
            usize::from(width.saturating_sub(8))
        );
        for &site in sites.iter().take(width as usize).skip(8) {
            assert!(added.iter().any(|e| e.source == site && sites[..8].contains(&e.target)));
            assert!(
                added.iter().any(|e| e.target == site)
                    || brain
                        .synapses()
                        .iter()
                        .any(|s| matches!(s.kind(), alife_core::CompiledSynapseKind::Recurrent) && s.target() == site)
            );
        }
        assert_eq!(state.dendritic_branches().branches().len(), 619);
        let mut sum = vec![0.; 2048];
        let receipt =
            alife_core::dendritic::apply_dendritic_conjunctions(&[1.; 2048], &mut sum, state.dendritic_branches())
                .unwrap();
        assert_eq!(receipt.branches_evaluated, 619);
        assert_eq!(receipt.gated_branches, 619);
        assert!(sum[512..].iter().any(|v| *v > 0.0));
        GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&brain, state.checkpoint()).unwrap();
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

#[test]
fn expression_searches_replay_beyond_the_shortlist_and_applies_the_edit_budget() {
    let replay = BoundedReplayBatch {
        schema_version: 1,
        canonical_digest: [0; 4],
        events: vec![],
        synapse_spans: (0..64)
            .map(|i| ReplaySynapseSpan { local_synapse_id: i, sample_start: i, sample_count: 1, reserved: 0 })
            .collect(),
        eligibility_samples: vec![ReplayEligibilitySample { event_index: 0, eligibility_q15: 100 }; 64],
    };
    for (budget, edits, gain, expected) in
        [(1, 1, 1., 1), (8, 1, 1., 7), (32, 2, 0., 0), (32, 2, 1., 31), (64, 3, 2., 63), (256, 4, 0.5, 256)]
    {
        let brain = build(architecture(512, 8, budget, edits, gain), Default::default());
        let evidence = replay.structural_evidence(&brain, false, |i| Some((i as u32, 400 + i as u32)));
        let mut sparse = replay.clone();
        sparse.synapse_spans.truncate(4);
        let short = sparse.structural_evidence(&brain, false, |i| Some((i as u32, 400 + i as u32)));
        assert_eq!(short.len(), if budget > 64 { 6 } else { expected.min(3) });
        assert_eq!(evidence.len(), expected);
        assert!(evidence.iter().all(|v| v.eligibility == (100. * gain) as u32));
        let mut state = inherited(&brain);
        let work = state.apply_structural_phase(&evidence).unwrap();
        assert_eq!(work.structural.accepted_edges as usize, expected.min(usize::from(edits)));
        assert_eq!(state.sparse_spans().iter().map(|s| s.edges.len()).sum::<usize>(), expected.min(usize::from(edits)));
    }
}

#[test]
fn expression_grows_from_the_actual_founder_up_to_the_hardware_ceiling() {
    let template = DendriticBranchSet::new(vec![DendriticBranch::new(
        44,
        0.1,
        0.25,
        vec![DendriticInputRef::new(11, 0.5).unwrap()],
    )
    .unwrap()])
    .unwrap();
    for count in [1, 63, 64, 65, 128, 511, 512, 513, 4096] {
        let brain = build(architecture(count, 8, 32, 1, 1.), Default::default());
        let fresh = GpuV11CausalState::for_phenotype(&brain).unwrap();
        assert_eq!(fresh.dendritic_branches().branches().len(), usize::from(count));
        let inherited = GpuV11CausalState::from_germline(&brain, template.clone(), Default::default(), vec![]).unwrap();
        let branches = inherited.dendritic_branches().branches();
        assert_eq!(branches.len(), usize::from(count));
        assert!(branches.contains(&template.branches()[0]));
        let checkpoint = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&brain, inherited.checkpoint()).unwrap();
        assert_eq!(checkpoint.v11_checkpoint.dendritic_branches, *inherited.dendritic_branches());
    }
}
