//! Compare identical receptor, weight, eligibility and physical credit conditions
//! across two strata in a doubled lobe. Only the selected variable changes.
use super::*;
use alife_core::{
    phenotype::selective_plasticity::{PlasticityStratum, SelectivePlasticityPlan, SourceProtection},
    CompiledSynapseKind, CriticalPeriod, DevelopmentState, NeuralReceptorActivation, NeuralReceptorClass,
    NormalizedScalar, OutcomeCreditPacket, PhenotypeGrowthMigration,
};
use alife_gpu_backend::{
    GpuBrainCheckpointSnapshot, GpuBrainHandle, GpuBrainRestoreRequest, GpuPhenotypeUpload, GpuV11Checkpoint,
};

const ID: OrganismId = OrganismId(4096);

struct Experiment {
    plan: SelectivePlasticityPlan,
    framework: SelectivePlasticityPlan,
    inputs: PhenotypeCompilerInputs,
    physiology: alife_core::CreaturePhenotype,
    topology: GpuV11Checkpoint,
    seed: GpuBrainCheckpointSnapshot,
    inherited: usize,
    neighbor: usize,
    reserve: usize,
    unchanged: usize,
    critical: CriticalPeriod,
}

impl Experiment {
    fn shared() -> &'static Self {
        static FIXTURE: std::sync::OnceLock<Experiment> = std::sync::OnceLock::new();
        FIXTURE.get_or_init(|| Self::new(false))
    }

    fn new(mute_appetite: bool) -> Self {
        let (mut inputs, mut source, mut physiology) = r86();
        if mute_appetite {
            // Isolate one inherited binding site. Preserve the other seven
            // lanes, action-specific profiles, and all rates/bounds.
            let mut parameters = serde_json::to_value(inputs.genome().plasticity_parameters()).unwrap();
            parameters["receptor_profile"][6] = serde_json::json!(0.0);
            physiology.brain_genome = inputs
                .genome()
                .clone()
                .with_plasticity_parameters(serde_json::from_value(parameters).unwrap())
                .unwrap();
            let capacity = BrainCapacityClass::n2048();
            inputs = PhenotypeCompilerInputs::try_new_with_n2048_candidate(
                physiology.brain_genome.clone(),
                &capacity,
                inputs.development().clone(),
                inputs.sensor_profile(),
                inputs.n2048_candidate_asset().unwrap().clone(),
            )
            .unwrap();
            source = PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap();
        }
        let growth = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
        let target = &growth.phenotype;
        let receipt = &growth.receipt;
        let old_index = source
            .replay_capture_plan()
            .global_synapse_ids()
            .iter()
            .copied()
            .find(|&i| {
                let s = &source.synapses()[i as usize];
                let receptor = &source.plasticity_receptors()[s.receptor_index() as usize];
                let projection = &source.projections()[s.route_index() as usize];
                matches!(s.kind(), CompiledSynapseKind::Recurrent)
                    && s.alpha() > 0.0
                    && receptor.learning_rate() > 0.0
                    && receptor.sleep_replay_rate() > 0.0
                    && (receptor.receptor_profile().weights()[6] == 0.0) == mute_appetite
                    && receptor.receptor_profile().weights()[7] != 0.0
                    && projection.projection_type() != alife_core::ProjectionType::LateralInhibition
            })
            .expect("active recurrent R86 replay edge");
        let old = &source.synapses()[old_index as usize];
        let inherited_index = receipt.source_to_target_synapses[old_index as usize] as usize;
        let plan = SelectivePlasticityPlan::compile(
            &source,
            &inputs,
            &growth,
            SourceProtection::AllInherited,
            None,
            &[old_index],
        )
        .unwrap();
        let mask = serde_json::json!({
            "schema":"qualia.framework_mask.v1",
            "protected_decoder_edits":[{"index":old_index,"lock":"freeze"}],
        })
        .to_string();
        let framework = SelectivePlasticityPlan::compile(
            &source,
            &inputs,
            &growth,
            SourceProtection::FrameworkV1(&mask),
            None,
            &[old_index],
        )
        .unwrap();
        assert_eq!(plan.phenotype(), framework.phenotype());
        let reserve_index = plan.recruited()[0] as usize;
        let brain = plan.phenotype();
        let lower = &brain.synapses()[inherited_index];
        let upper = &brain.synapses()[reserve_index];
        let region = brain.lobe_layout().lobe_by_neuron_index(lower.target()).unwrap();
        assert!(region.contains_neuron(upper.target()));
        assert_eq!(upper.target() - lower.target(), region.len / 2);
        assert_eq!(lower.receptor_index(), upper.receptor_index());
        assert_eq!(lower.alpha(), upper.alpha());
        assert_eq!(lower.route_index(), upper.route_index());
        assert_eq!(plan.strata()[inherited_index], PlasticityStratum::Protected);
        assert_eq!(plan.strata()[reserve_index], PlasticityStratum::Reserve);
        let unchanged_index = brain
            .synapses()
            .iter()
            .enumerate()
            .find(|(id, s)| {
                s.route_index() == old.route_index()
                    && plan.strata()[*id] == PlasticityStratum::Reserve
                    && s.alpha() == 0.0
                    && s.receptor_index() == 0
            })
            .unwrap()
            .0;
        let upload = GpuPhenotypeUpload::try_from(brain).unwrap();
        let local = |index: usize| upload.canonical_to_local_synapse[index] as usize;
        let inherited = local(inherited_index);
        let neighbor = local(
            brain
                .synapses()
                .iter()
                .enumerate()
                .position(|(index, s)| {
                    framework.strata()[index] == PlasticityStratum::Inherited
                        && s.route_index() == lower.route_index()
                        && s.alpha() == lower.alpha()
                        && s.receptor_index() == lower.receptor_index()
                })
                .expect("unmasked neighbor on the same route"),
        );
        let reserve = local(reserve_index);
        let unchanged = local(unchanged_index);
        assert!(upload.replay_capture_local_synapse_ids.contains(&(inherited as u32)));
        assert!(!upload.replay_capture_local_synapse_ids.contains(&(reserve as u32)));
        let dormant = target.synapses().iter().filter(|s| s.receptor_index() == 0 && s.alpha() == 0.0).count();
        assert!(dormant >= 32_768);
        let fixed = source.synapses().iter().filter(|s| s.receptor_index() == 0).count();
        eprintln!("R86 inherited fixed={fixed}/32768, migrated dormant={dormant}, receptor rows={}, protected lower={} -> {}, recruited peer={} -> {}, target lobe={:?}",
            brain.plasticity_receptors().len(), inherited_index, inherited, reserve_index, reserve, region.kind);
        let critical = CriticalPeriod {
            lobe: region.kind,
            opens_at: Tick::new(1),
            closes_at: Tick::new(80),
            plasticity_bias: NormalizedScalar::new(0.75).unwrap(),
        };
        let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
        assert!(backend.insert_brain(ID, brain.clone()).is_err(), "research class entered production");
        let handle = backend.insert_research_brain(ID, brain.clone()).unwrap();
        let topology = GpuV11Checkpoint::canonical_for_phenotype(&source)
            .unwrap()
            .transport_growth_topology(&receipt.source_to_target_neurons, brain.neuron_count())
            .unwrap();
        backend.restore_v11(handle, topology.clone()).unwrap();
        // Live eligibility needs a real, sealed journal clock anchor. Never
        // synthesize an event or bypass the checkpoint validator.
        let input = terrain_frame(ID, 5);
        let (frame, tick) = support::tick_with_receptors(&mut backend, handle, brain, &physiology, &input).unwrap();
        let (patch, receptors) = sealed_reward_for_development(
            handle,
            brain,
            inputs.genome(),
            inputs.development().clone(),
            &physiology,
            &frame,
            &tick,
            1,
            BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
        );
        backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
        let mut parts = backend.snapshot_brain(handle, Tick::new(8)).unwrap().into_parts();
        // Causal control only. Dormant peers have no incoming stimulation from
        // the inherited layer. Seed matched traces through a validated snapshot.
        assert_eq!((parts.active_weight_bank, parts.active_eligibility_bank), (1, 1));
        for index in [inherited, neighbor, reserve, unchanged] {
            parts.recurrent_eligibility_bank_1_bits[index] = 0.625f32.to_bits();
        }
        for index in [inherited, neighbor, unchanged] {
            parts.fast_bank_1_bits[index] = 0.0625f32.to_bits();
            parts.lifetime_bank_1_bits[index] = 0.125f32.to_bits();
        }
        parts.fast_bank_1_bits[reserve] = 0;
        let seed = GpuBrainCheckpointSnapshot::try_from_parts(parts).unwrap();
        Self { plan, framework, inputs, physiology, topology, seed, inherited, neighbor, reserve, unchanged, critical }
    }

    fn age(&self, maturation: f32) -> DevelopmentState {
        let mut age = DevelopmentState::new(
            self.inputs.genome().id,
            Tick::new((maturation * 100.0) as u64),
            NormalizedScalar::new(maturation).unwrap(),
        );
        if maturation < 0.8 {
            age.open_critical_periods.push(self.critical);
        }
        age
    }

    fn restore(&self, age: &DevelopmentState, selective: bool) -> (GpuClosedLoopBackend, GpuBrainHandle) {
        let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
        let restore = backend
            .restore_research_brain_with_topology(
                ID,
                self.plan.phenotype().clone(),
                Some(self.topology.clone()),
                GpuBrainRestoreRequest::try_new(self.seed.clone()).unwrap(),
            )
            .unwrap();
        let handle = restore.handle;
        if selective {
            // Refresh the same residence through the normal runtime age path,
            // including changes of maturity inside the same open period.
            backend.bind_selective_plasticity(handle, &self.plan, &self.age(0.1)).unwrap();
        }
        backend.set_developmental_plasticity(handle, age, self.inputs.genome().plasticity_parameters()).unwrap();
        (backend, handle)
    }

    fn decision(
        &self,
        backend: &mut GpuClosedLoopBackend,
        handle: GpuBrainHandle,
        age: DevelopmentState,
        harm: bool,
    ) -> (alife_core::ExperiencePatch, alife_core::NeuralReceptorFrame) {
        let brain = self.plan.phenotype();
        let input = terrain_frame(ID, 10);
        let (frame, tick) = support::tick_with_receptors(backend, handle, brain, &self.physiology, &input).unwrap();
        let event = if harm {
            BodyEventDelta { damage: 0.8, energy: -0.2, ..BodyEventDelta::zero() }
        } else {
            BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() }
        };
        sealed_reward_for_development(
            handle,
            brain,
            self.inputs.genome(),
            age,
            &self.physiology,
            &frame,
            &tick,
            2,
            event,
        )
    }

    fn measure(&self, selective: bool, maturation: f32, appetitive: f32, aversive: f32, harm: bool) -> f32 {
        let age = self.age(maturation);
        let (mut backend, handle) = self.restore(&age, selective);
        let before = backend.plasticity_probe_for_test(handle).unwrap();
        let (patch, mut receptors) = self.decision(&mut backend, handle, age, harm);
        receptors.activations = vec![
            NeuralReceptorActivation { class: NeuralReceptorClass::PlasticityAppetitive, signal: appetitive },
            NeuralReceptorActivation { class: NeuralReceptorClass::PlasticityAversive, signal: aversive },
        ];
        let packet =
            OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
        let lanes = *packet.modulator().frame().lanes();
        assert_eq!(lanes[if harm { 6 } else { 7 }], 0.0);
        backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
        let waking = backend.plasticity_probe_for_test(handle).unwrap();
        let delta = f32::from_bits(waking.active_fast[self.reserve]);
        assert_ne!(delta, 0.0);
        assert_eq!(waking.active_lifetime, before.active_lifetime);
        assert_eq!(waking.active_fast[self.unchanged], before.active_fast[self.unchanged]);
        if selective {
            assert_eq!(waking.active_fast[self.inherited], before.active_fast[self.inherited]);
            assert_eq!(waking.active_fast.iter().zip(&before.active_fast).filter(|(a, b)| a != b).count(), 1);
        } else {
            assert_ne!(waking.active_fast[self.inherited], before.active_fast[self.inherited]);
        }
        let (replay, request, staged) = stage_sleep(&mut backend, handle, 1);
        assert!(replay.eligibility_samples.iter().any(|s| s.eligibility_q15 != 0));
        let receipt = backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap();
        let slept = backend.plasticity_probe_for_test(handle).unwrap();
        assert_ne!(slept.active_lifetime[self.reserve], 0);
        assert_ne!(slept.active_fast[self.reserve], waking.active_fast[self.reserve]);
        assert_eq!(slept.active_fast[self.unchanged], before.active_fast[self.unchanged]);
        assert_eq!(slept.active_lifetime[self.unchanged], before.active_lifetime[self.unchanged]);
        if selective {
            assert_eq!(receipt.replay_induced_fast_l1, 0.0, "all captured rows are protected");
            for i in 0..slept.active_fast.len() {
                if i != self.reserve {
                    assert_eq!(slept.active_fast[i], before.active_fast[i], "fast row {i}");
                    assert_eq!(slept.active_lifetime[i], before.active_lifetime[i], "lifetime row {i}");
                }
            }
        } else {
            assert_ne!(slept.active_lifetime[self.inherited], before.active_lifetime[self.inherited]);
            assert!(receipt.replay_induced_fast_l1 > 0.0);
        }
        eprintln!("selective={selective} maturation={maturation} measured chemical lanes={:?} reserve_delta={delta:e} replay_l1={}", &lanes[6..], receipt.replay_induced_fast_l1);
        delta
    }
}

#[test]
fn same_lobe_chemistry_taper_and_sleep_on_native_wgsl() {
    let f = Experiment::shared();
    let adult = f.measure(true, 1.0, 1.0, 0.0, false);
    assert_eq!(adult, f.measure(false, 1.0, 1.0, 0.0, false));
    let unmodulated = f.measure(false, 0.2, 1.0, 0.0, false);
    let early = f.measure(true, 0.2, 1.0, 0.0, false);
    let late = f.measure(true, 0.6, 1.0, 0.0, false);
    assert!(early.abs() > late.abs() && late.abs() > unmodulated.abs() && unmodulated.abs() >= adult.abs());
    let no_chemistry = f.measure(true, 0.2, 0.0, 0.0, false);
    assert_eq!(no_chemistry, f.measure(false, 0.2, 0.0, 0.0, false));
    assert_eq!(no_chemistry, f.measure(true, 0.2, 0.0, 1.0, false));
    let harm = f.measure(true, 0.2, 0.0, 1.0, true);
    assert!(harm.abs() > f.measure(false, 0.2, 0.0, 1.0, true).abs());
    assert_ne!(harm.signum(), early.signum());
}

#[test]
fn appetitive_knockout_keeps_aversive_plasticity_on_the_same_receptor() {
    let f = Experiment::new(true);
    let positive = f.measure(true, 0.2, 1.0, 0.0, false);
    assert_eq!(positive, f.measure(false, 0.2, 1.0, 0.0, false));
    assert_eq!(positive, f.measure(true, 0.2, 0.0, 0.0, false));
    let harm = f.measure(true, 0.2, 0.0, 1.0, true);
    assert!(harm.abs() > f.measure(false, 0.2, 0.0, 1.0, true).abs());
}

#[test]
fn framework_lock_is_local_to_the_mapped_synapse_through_sleep() {
    let f = Experiment::shared();
    let age = f.age(0.2);
    let (mut backend, handle) = f.restore(&age, false);
    backend.bind_selective_plasticity(handle, &f.framework, &age).unwrap();
    let (mut ordinary, control) = f.restore(&age, false);
    let before = backend.plasticity_probe_for_test(handle).unwrap();
    let learn = |backend: &mut GpuClosedLoopBackend, handle| {
        let (patch, mut receptors) = f.decision(backend, handle, age.clone(), false);
        receptors.activations =
            vec![NeuralReceptorActivation { class: NeuralReceptorClass::PlasticityAppetitive, signal: 1.0 }];
        backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap()
    };
    let receipt = learn(&mut backend, handle);
    learn(&mut ordinary, control);
    assert!(receipt.fast_weights_changed > 1);
    let wake = backend.plasticity_probe_for_test(handle).unwrap();
    let unbound = ordinary.plasticity_probe_for_test(control).unwrap();
    assert_eq!(wake.active_fast[f.inherited], before.active_fast[f.inherited]);
    assert_ne!(unbound.active_fast[f.inherited], before.active_fast[f.inherited]);
    assert_ne!(wake.active_fast[f.neighbor], before.active_fast[f.neighbor]);
    assert_eq!(wake.active_fast[f.neighbor], unbound.active_fast[f.neighbor]);
    assert!(f32::from_bits(wake.active_fast[f.reserve]).abs() > f32::from_bits(unbound.active_fast[f.reserve]).abs());
    let (_, request, staged) = stage_sleep(&mut backend, handle, 1);
    let sleep = backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap();
    let after = backend.plasticity_probe_for_test(handle).unwrap();
    let (_, request, staged) = stage_sleep(&mut ordinary, control, 1);
    ordinary.commit_sleep_consolidation(control, &request, &staged.staged).unwrap();
    let control_after = ordinary.plasticity_probe_for_test(control).unwrap();
    assert!(sleep.replay_induced_fast_l1 > 0.0);
    assert_eq!(after.active_fast[f.inherited], before.active_fast[f.inherited]);
    assert_eq!(after.active_lifetime[f.inherited], before.active_lifetime[f.inherited]);
    assert_ne!(after.active_lifetime[f.neighbor], before.active_lifetime[f.neighbor]);
    assert_eq!(after.active_lifetime[f.neighbor], control_after.active_lifetime[f.neighbor]);
    assert_eq!(after.active_fast[f.neighbor], control_after.active_fast[f.neighbor]);
    eprintln!(
        "framework changed={} protected_local={} plastic_neighbor={} replay_l1={}",
        receipt.fast_weights_changed, f.inherited, f.neighbor, sleep.replay_induced_fast_l1
    );
}

#[test]
fn invalid_research_state_cannot_publish_a_bank() {
    let f = Experiment::shared();
    let age = f.age(0.2);
    let (mut backend, handle) = f.restore(&age, true);
    let mut bad = age.clone();
    bad.age_ticks = Tick::new(90);
    assert!(backend.set_developmental_plasticity(handle, &bad, f.inputs.genome().plasticity_parameters()).is_err());
    assert!(backend.bind_selective_plasticity(handle, &f.plan, &age).is_err());
    let (patch, receptors) = f.decision(&mut backend, handle, age, false);
    let before = backend.plasticity_probe_for_test(handle).unwrap();
    backend.invalidate_first_stratum_for_test(handle).unwrap();
    assert!(backend.apply_sealed_outcome(handle, &patch, &receptors).is_err());
    let after = backend.plasticity_probe_for_test(handle).unwrap();
    assert_eq!(after.receipt[3], 512);
    assert_eq!(&after.receipt[6..10], &[4, 256, 0, 0]);
    assert_eq!(after.active_lifetime, before.active_lifetime);
    assert_eq!(after.active_fast, before.active_fast);
    assert_eq!(after.pending, before.pending);
    assert_eq!(after.host_generations, before.host_generations);
    assert_eq!(after.replay_events, before.replay_events);
    assert_eq!(after.replay_samples, before.replay_samples);
}

#[test]
fn an_inserted_sparse_edge_cannot_reindex_live_permissions() {
    let f = Experiment::shared();
    let (mut backend, handle) = f.restore(&f.age(0.2), true);
    let checkpoint = backend.checkpoint_v11(handle).unwrap();
    let evidence = alife_core::CoactivationEvidence {
        region: 0,
        source: 2,
        target: 3,
        coactivation: 100,
        eligibility: 0,
        concept_gap_support: 0,
    };
    let mut proposed = alife_gpu_backend::GpuV11CausalState::restore(checkpoint.clone()).unwrap();
    assert_eq!(proposed.apply_structural_phase(&[evidence]).unwrap().structural.accepted_edges, 1);
    assert!(backend.apply_v11_structural_phase(handle, &[evidence]).is_err());
    assert_eq!(backend.checkpoint_v11(handle).unwrap(), checkpoint);
    assert!(backend.restore_v11(handle, proposed.checkpoint()).is_err());
    assert_eq!(backend.checkpoint_v11(handle).unwrap(), checkpoint);
}

#[test]
fn unbound_sleep_output_cannot_cross_a_framework_binding() {
    let f = Experiment::shared();
    let age = f.age(0.2);
    let (mut source, old_handle) = f.restore(&age, false);
    let (replay, request, staged) = stage_sleep(&mut source, old_handle, 1);
    let unbound = source.snapshot_completed_sleep_staging(old_handle, &request, &staged.staged).unwrap();
    assert!(source.bind_selective_plasticity(old_handle, &f.plan, &age).is_err());
    let (mut destination, handle) = f.restore(&age, true);
    let before = destination.plasticity_probe_for_test(handle).unwrap();
    assert!(destination.restore_completed_sleep_staging(handle, &request, &replay, &staged.staged, unbound).is_err());
    let after = destination.plasticity_probe_for_test(handle).unwrap();
    assert_eq!(before.active_fast, after.active_fast);
    assert_eq!(before.active_lifetime, after.active_lifetime);
    assert_eq!(before.host_generations, after.host_generations);
    let (_, request, staged) = stage_sleep(&mut destination, handle, 1);
    destination.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap();
    let slept = destination.plasticity_probe_for_test(handle).unwrap();
    assert_eq!(slept.active_fast[f.inherited], before.active_fast[f.inherited]);
    assert_eq!(slept.active_lifetime[f.inherited], before.active_lifetime[f.inherited]);
}

#[test]
fn corrupt_mask_cannot_stage_sleep_or_consume_the_journal() {
    let f = Experiment::shared();
    let age = f.age(0.2);
    let (mut backend, handle) = f.restore(&age, true);
    let (patch, receptors) = f.decision(&mut backend, handle, age, false);
    backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
    let before = backend.plasticity_probe_for_test(handle).unwrap();
    let replay = backend.build_sleep_replay_batch(handle).unwrap();
    let request =
        backend.prepare_sleep_consolidation(handle, alife_core::ConsolidationIntent { cycle_id: 1 }, &replay).unwrap();
    backend.invalidate_first_stratum_for_test(handle).unwrap();
    assert_eq!(
        backend.submit_sleep_consolidation(handle, &request, &replay),
        Err(alife_core::ScaffoldContractError::NeuralBackendUnavailable)
    );
    assert!(matches!(backend.state(), alife_gpu_backend::GpuBackendState::DeviceLost { .. }));
    // Rejection quarantines the backend. Compare the journal, including its
    // physical layout and cursor, via the read-only device probe.
    let after = backend.plasticity_probe_for_test(handle).unwrap();
    assert_eq!(after.receipt[3], 512, "WGSL must reject the malformed stratum");
    assert_eq!(after.learning, before.learning);
    assert_eq!(after.pending, before.pending);
    assert_eq!(after.active_fast, before.active_fast);
    assert_eq!(after.active_lifetime, before.active_lifetime);
    assert_eq!(after.host_generations, before.host_generations);
    assert_eq!(after.replay_events, before.replay_events);
    assert_eq!(after.replay_spans, before.replay_spans);
    assert_eq!(after.replay_samples, before.replay_samples);
    assert_eq!(
        backend.build_sleep_replay_batch(handle),
        Err(alife_core::ScaffoldContractError::NeuralBackendUnavailable)
    );
}
