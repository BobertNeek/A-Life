//! Unseeded counterpoint to the controlled eligibility experiment. The reference
//! follows research_growth_gpu and discards its pending transaction. Only the
//! protected research copy consumes the observed physiological transition.
use super::{r86_germline, support, terrain_frame};
use alife_core::{
    phenotype::selective_plasticity::{PlasticityStratum, SelectivePlasticityPlan, SourceProtection},
    BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainPhenotype, CognitiveContextFrame, CompiledSynapseKind,
    CreaturePhenotype, DecisionSnapshot, DevelopmentState, ExperiencePatch, ExperienceSequenceId,
    FinalizedMemoryRecall, JointMotorCondition, JointPhysicalOutcome, MeasuredPhysiologyTransition,
    NeuralReceptorEffects, NeuralReceptorFrame, NeuralReceptorPhenotype, NeuralThrottleLevel, NormalizedScalar,
    OrganismId, OutcomeCreditPacket, PerceptionFrame, PhenotypeCompiler, PhenotypeCompilerInputs,
    PhenotypeGrowthMigration, PhysicalActionOutcome, PhysicalContactKind, PostActionOutcome, PreActionSnapshot,
    PredictionTargetReceipt, ProjectionType, SemanticStateVector, SensoryChannels, SensorySnapshot, SignedValence,
    Tick, Vec3f,
};
use alife_gpu_backend::{
    GpuBrainCheckpointParts, GpuBrainHandle, GpuBrainRestoreRequest, GpuClosedLoopBackend,
    GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuClosedLoopTick, GpuPhenotypeUpload,
    GpuV11CausalState, GpuV11Checkpoint,
};

const ID: OrganismId = OrganismId(57);

#[path = "selective_grounded.rs"]
mod grounded;
#[path = "selective_recall.rs"]
mod recall;

fn observation(before: &BiochemistryState, audible: bool) -> (PerceptionFrame, FinalizedMemoryRecall) {
    let terrain = terrain_frame(ID, before.tick.raw());
    let sensory = if audible {
        terrain.sensory().clone()
    } else {
        SensorySnapshot::new(ID, before.tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap()
    };
    let frame = PerceptionFrame::new(
        ID,
        before.tick,
        terrain.sensor_profile(),
        sensory,
        terrain.body(),
        before.homeostasis,
        terrain.candidates().to_vec(),
        terrain.profile_provenance(),
        terrain.grounded_object_slots().to_vec(),
    )
    .unwrap();
    support::empty_recall(&frame)
}

struct Residence {
    gpu: GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    expression: NeuralReceptorPhenotype,
}

impl Residence {
    fn new(brain: &BrainPhenotype, topology: &GpuV11Checkpoint) -> Self {
        let mut gpu = GpuClosedLoopBackend::new_test_session().unwrap();
        let handle = gpu.insert_research_brain(ID, brain.clone()).unwrap();
        gpu.restore_v11(handle, topology.clone()).unwrap();
        assert!(gpu.checkpoint_v11(handle).unwrap() == *topology);
        Self { gpu, handle, expression: NeuralReceptorPhenotype::compile(brain).unwrap() }
    }

    fn cold_state(&mut self, tick: Tick) -> GpuBrainCheckpointParts {
        let state = self.gpu.snapshot_brain(self.handle, tick).unwrap().into_parts();
        for bank in [
            &state.fast_bank_0_bits,
            &state.fast_bank_1_bits,
            &state.lifetime_bank_0_bits,
            &state.lifetime_bank_1_bits,
            &state.recurrent_eligibility_bank_0_bits,
            &state.recurrent_eligibility_bank_1_bits,
            &state.decoder_eligibility_bank_0_bits,
            &state.decoder_eligibility_bank_1_bits,
            &state.activation_a_bits,
            &state.activation_b_bits,
        ] {
            assert!(bank.iter().all(|&bits| f32::from_bits(bits) == 0.0));
        }
        state
    }

    fn observe(
        &mut self,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        receptors: &NeuralReceptorFrame,
    ) -> GpuClosedLoopTick {
        let generation = self.gpu.runtime_counters_for_test().0 + 1;
        crate::install_full_recorded_pressures(&mut self.gpu, &[(self.handle, frame)], frame.tick(), generation);
        self.dispatch(frame, recall, receptors)
    }

    fn dispatch(
        &mut self,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        receptors: &NeuralReceptorFrame,
    ) -> GpuClosedLoopTick {
        let effects = NeuralReceptorEffects::from_frame(receptors, &self.expression).unwrap();
        let upload = self
            .gpu
            .prepare_memory_context_upload(self.handle, frame, recall)
            .unwrap()
            .bind_neural_receptor_effects(effects)
            .unwrap();
        let input = GpuClosedLoopMemoryTickInput::try_new(self.handle, frame, &upload).unwrap();
        let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
        let tick = self.gpu.tick_memory_batch(&batch).unwrap().remove(0);
        assert_eq!(tick.throttle.level, NeuralThrottleLevel::Full);
        tick
    }
}

// There is no world executor in this detached fixture. Report no completed
// physical action, food, contact, prediction error, frustration or reward.
// Only the body's own metabolism can supply a consequence.
fn seal(
    brain: &BrainPhenotype,
    body: &CreaturePhenotype,
    frame: &PerceptionFrame,
    recall: &FinalizedMemoryRecall,
    step: &GpuClosedLoopTick,
    measured: MeasuredPhysiologyTransition,
    sequence: ExperienceSequenceId,
) -> ExperiencePatch {
    let selected = step.selection.candidate_index;
    let command = frame.candidates()[usize::from(selected)].to_command(ID, step.selection.confidence).unwrap();
    let action_id = command.action_id;
    let bundle = alife_core::factorized_motor_bundle_for_candidates(
        ID,
        sequence,
        frame.tick(),
        frame,
        step.factorized_motor_candidates,
        &brain.candidate_decoder().factorized_motor_channels(brain).unwrap(),
        &command,
        selected,
        step.speech_payload.as_ref(),
        false,
    )
    .unwrap();
    step.pending_eligibility.identity().joint_selection().unwrap().validate_bundle(&bundle).unwrap();
    let pre = PreActionSnapshot::from_neural_frame(
        sequence,
        step.handle.class_id(),
        brain.phenotype_hash(),
        body.brain_genome.id,
        body.brain_genome.schema_version,
        body.development_state_at(frame.tick()).unwrap(),
        frame.clone(),
    )
    .unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        sequence,
        brain.phenotype_hash(),
        step.dispatch_generation,
        step.active_activation_side,
        frame,
        step.selection,
        command,
    )
    .unwrap()
    .with_finalized_memory_recall(frame, recall, selected)
    .unwrap();
    let drives =
        |state: &BiochemistryState| SemanticStateVector::new(state.homeostasis.drives.to_array().to_vec()).unwrap();
    let target = PredictionTargetReceipt::for_successor(
        ID,
        sequence,
        action_id,
        frame.tick(),
        frame.frame_digest().0,
        drives(&measured.before),
        JointMotorCondition::from_bundle(&bundle).unwrap(),
        drives(&measured.after),
    )
    .unwrap();
    let physical = PhysicalActionOutcome {
        contact: PhysicalContactKind::None,
        target_entity: None,
        displacement: Vec3f::ZERO,
        collision_normal: None,
        energy_cost: NormalizedScalar::ZERO,
    };
    let work = step.v11_work.cognitive;
    let outcome = PostActionOutcome::new(
        ID,
        sequence,
        measured.after.tick,
        false,
        physical,
        measured.homeostatic_delta,
        SignedValence::ZERO,
        NormalizedScalar::ZERO,
        NormalizedScalar::new(measured.aversive_harm()).unwrap(),
        measured.energy_delta,
        NormalizedScalar::ZERO,
    )
    .unwrap()
    .with_measured_physiology(measured)
    .unwrap()
    .with_v11_joint(JointPhysicalOutcome::new(physical, Vec::new()).unwrap(), work)
    .unwrap();
    ExperiencePatch::new_v11_with_decision(
        pre,
        decision,
        bundle,
        outcome,
        target,
        work,
        CognitiveContextFrame::empty(ID, sequence, frame.tick()).unwrap(),
    )
    .unwrap()
}

fn banks(parts: &GpuBrainCheckpointParts) -> (&[u32], &[u32], &[u32]) {
    let (fast, lifetime) = match parts.active_weight_bank {
        0 => (&parts.fast_bank_0_bits, &parts.lifetime_bank_0_bits),
        1 => (&parts.fast_bank_1_bits, &parts.lifetime_bank_1_bits),
        _ => panic!("invalid active weight bank"),
    };
    let eligibility = match parts.active_eligibility_bank {
        0 => &parts.recurrent_eligibility_bank_0_bits,
        1 => &parts.recurrent_eligibility_bank_1_bits,
        _ => panic!("invalid active eligibility bank"),
    };
    (fast, lifetime, eligibility)
}

fn verify_restore(subject: &mut Residence, rebuilt: &SelectivePlasticityPlan, age: &DevelopmentState, end: Tick) {
    let topology = subject.gpu.checkpoint_live_topology(subject.handle).unwrap();
    let snapshot = subject.gpu.snapshot_brain(subject.handle, end).unwrap();
    let digest = snapshot.canonical_digest();
    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let receipt = restored
        .restore_research_brain_with_topology(
            ID,
            rebuilt.phenotype().clone(),
            Some(topology.v11_checkpoint),
            GpuBrainRestoreRequest::try_new(snapshot.clone()).unwrap(),
        )
        .unwrap();
    restored.bind_selective_plasticity(receipt.handle, rebuilt, age).unwrap();
    let actual = restored.snapshot_brain(receipt.handle, end).unwrap();
    assert_eq!(actual.canonical_digest(), digest);
    assert!(actual.into_parts() == snapshot.into_parts(), "restored banks or private state changed");
    assert_eq!(restored.checkpoint_live_topology(receipt.handle).unwrap().canonical_digest, topology.canonical_digest);
    eprintln!("reconstructed plan and exact neural restore {digest:016x?}");
}

struct R86Growth {
    inputs: PhenotypeCompilerInputs,
    body: CreaturePhenotype,
    source: BrainPhenotype,
    growth: PhenotypeGrowthMigration,
    topology: GpuV11Checkpoint,
}

fn r86_growth() -> R86Growth {
    // Match the detached migration fixture: compile the actual certified
    // inputs, then transport the separate germline graph, including KV gates.
    let (inputs, wiring, body) = r86_germline();
    let source = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
    let growth = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
    let topology = GpuV11CausalState::from_germline(
        &source,
        wiring.dendritic_branches,
        wiring.vnext_config,
        wiring.vnext_sparse_edges,
    )
    .unwrap()
    .checkpoint()
    .transport_growth_topology(&growth.receipt.source_to_target_neurons, growth.phenotype.neuron_count())
    .unwrap();
    R86Growth { inputs, body, source, growth, topology }
}

#[test]
fn r86_natural_reserve_eligibility_and_restore() {
    let R86Growth { inputs, body, source, growth, topology } = r86_growth();
    let receipt = &growth.receipt;
    let templates = source
        .synapses()
        .iter()
        .enumerate()
        .filter_map(|(id, row)| {
            (row.kind() == CompiledSynapseKind::Recurrent
                && row.alpha() > 0.0
                && source.projections()[row.route_index() as usize].projection_type()
                    != ProjectionType::LateralInhibition
                && source.plasticity_receptors()[row.receptor_index() as usize].learning_rate() > 0.0)
                .then_some(id as u32)
        })
        .collect::<Vec<_>>();
    assert_eq!(templates.len(), 23_040);
    let compile = || {
        SelectivePlasticityPlan::compile(&source, &inputs, &growth, SourceProtection::AllInherited, None, &templates)
            .unwrap()
    };
    let plan = compile();
    let brain = plan.phenotype();
    let upload = GpuPhenotypeUpload::try_from(brain).unwrap();
    let original = GpuPhenotypeUpload::try_from(&growth.phenotype).unwrap();
    assert!(original.canonical_to_local_synapse == upload.canonical_to_local_synapse);
    assert!(original.genetic_weights == upload.genetic_weights);
    assert!(original.neuron_dynamics == upload.neuron_dynamics);
    let local = |id: u32| upload.canonical_to_local_synapse[id as usize] as usize;
    let mut reserve = vec![true; brain.neuron_count() as usize];
    for &id in &receipt.source_to_target_neurons {
        reserve[id as usize] = false;
    }
    let upper = |id: u32| reserve[id as usize];
    let mut recruited = vec![false; brain.synapses().len()];
    for &id in plan.recruited() {
        let row = &brain.synapses()[id as usize];
        assert!(upper(row.source()) && upper(row.target()));
        assert_eq!(plan.strata()[id as usize], PlasticityStratum::Reserve);
        assert!(row.alpha() > 0.0 && row.receptor_index() != 0 && row.genetic_weight() == 0.0);
        recruited[local(id)] = true;
    }
    assert_eq!(recruited.iter().filter(|&&r| r).count(), templates.len());
    for &id in &receipt.source_to_target_synapses {
        assert_eq!(plan.strata()[id as usize], PlasticityStratum::Protected);
        assert!(!recruited[local(id)]);
    }

    let zero_leak = brain.neuron_dynamics().iter().zip(&reserve).filter(|(d, r)| **r && d.leak() == 0.0).count();
    let sensors = brain.sensor_encoder().assignments().iter().filter(|a| upper(a.target_neuron())).count();
    let crossings = brain
        .synapses()
        .iter()
        .filter(|s| {
            s.kind() == CompiledSynapseKind::Recurrent
                && !upper(s.source())
                && upper(s.target())
                && s.genetic_weight() != 0.0
        })
        .count();
    let branches = topology.dendritic_branches.branches().iter().filter(|b| upper(b.target)).count();
    let edges = topology.vnext_sparse_edges.iter().filter(|e| upper(e.target)).count();
    eprintln!("reserve zero_leak={zero_leak}/2048 sensors={sensors} inherited_inputs={crossings} branches={branches} vnext={edges}");

    let mut baseline = Residence::new(&growth.phenotype, &topology);
    let mut subject = Residence::new(brain, &topology);
    let hardware = subject.gpu.hardware_receipt();
    eprintln!(
        "native {} {} protected={} recruited={}",
        hardware.backend_api,
        hardware.adapter_name,
        receipt.source_to_target_synapses.len(),
        templates.len()
    );
    assert_eq!(subject.expression, baseline.expression);
    let mut before = BiochemistryState::new(&body, Tick::new(1001)).unwrap();
    let mut age = body.development_state_at(before.tick).unwrap();
    subject.gpu.bind_selective_plasticity(subject.handle, &plan, &age).unwrap();
    let mut previous = subject.cold_state(before.tick);
    let mut inherited_support = 0;
    let mut credited = 0;
    let mut seen = vec![false; templates.len()];
    let mut learned = vec![false; templates.len()];

    // Take each decision one tick before a metabolic boundary, advancing
    // continuously with no injected body events between observations.
    for (i, audible) in [true, false, true].into_iter().enumerate() {
        if i > 0 {
            let tick = Tick::new(1001 + i as u64 * u64::from(before.cadence.metabolism_ticks));
            before = before.advance(tick, BodyEventDelta::zero(), &body).unwrap();
        }
        age = body.development_state_at(before.tick).unwrap();
        for arm in [&mut baseline, &mut subject] {
            arm.gpu.set_developmental_plasticity(arm.handle, &age, inputs.genome().plasticity_parameters()).unwrap();
        }
        let receptors = before.neural_receptor_frame(&body).unwrap();
        let (frame, recall) = observation(&before, audible);
        let reference = baseline.observe(&frame, &recall, &receptors);
        let step = subject.observe(&frame, &recall, &receptors);
        assert_eq!(reference.frame_digest, step.frame_digest);
        assert_eq!(reference.throttle.enabled_route_ids, step.throttle.enabled_route_ids);
        assert_eq!(reference.throttle.microsteps, step.throttle.microsteps);
        // Read the reference's actual staged traces before discarding them.
        // The reference never receives an unprotected learning commit.
        let control = baseline.gpu.snapshot_brain(baseline.handle, before.tick).unwrap().into_parts();
        let control_pending = match control.active_eligibility_bank {
            0 => &control.recurrent_eligibility_bank_1_bits,
            1 => &control.recurrent_eligibility_bank_0_bits,
            _ => panic!("invalid reference eligibility bank"),
        };
        baseline.gpu.discard_pending_eligibility(baseline.handle, reference.pending_eligibility.identity()).unwrap();
        let after = before.advance(Tick::new(before.tick.raw() + 1), BodyEventDelta::zero(), &body).unwrap();
        let transition = MeasuredPhysiologyTransition::new(before, after).unwrap();
        let patch = seal(brain, &body, &frame, &recall, &step, transition, ExperienceSequenceId(i as u64 + 1));
        let credit =
            OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
        let lanes = *credit.modulator().frame().lanes();
        credited += usize::from(lanes.iter().any(|&x| x != 0.0));
        let result = subject.gpu.apply_sealed_outcome(subject.handle, &patch, &receptors).unwrap();
        let current = subject.gpu.snapshot_brain(subject.handle, after.tick).unwrap().into_parts();
        assert_eq!(current.replay_journal_event_count, i as u32 + 1);
        assert_eq!(current.active_eligibility_generation, previous.active_eligibility_generation + 1);
        if !learned.contains(&true) {
            assert_eq!(reference.selection.candidate_index, step.selection.candidate_index);
            assert_eq!(reference.selection.logit.to_bits(), step.selection.logit.to_bits());
            assert_eq!(reference.factorized_motor_candidates, step.factorized_motor_candidates);
            assert!(control.activation_a_bits == current.activation_a_bits);
            assert!(control.activation_b_bits == current.activation_b_bits);
        }
        let (old_fast, old_lifetime, _) = banks(&previous);
        let (fast, lifetime, eligibility) = banks(&current);
        assert!(old_lifetime == lifetime);
        for (id, &is_peer) in recruited.iter().enumerate() {
            if !is_peer {
                assert_eq!(fast[id], old_fast[id], "protected or dormant GPU row {id}");
            }
        }
        // These are the actual opposite pre- and post-synaptic sides used
        // by accumulate_recurrent_eligibility, not consecutive world frames.
        let (pre, post) = if current.active_activation_side == 0 {
            (&current.activation_b_bits, &current.activation_a_bits)
        } else {
            (&current.activation_a_bits, &current.activation_b_bits)
        };
        let mut scheduled = 0;
        let mut coactive = 0;
        let mut reference_traces = 0;
        let mut lower_traces = 0;
        let mut upper_traces = 0;
        let mut updates = 0;
        for (j, (&old, &new)) in templates.iter().zip(plan.recruited()).enumerate() {
            let id = local(new);
            let meta = &upload.synapse_learning_metadata[id];
            let route = brain.synapses()[new as usize].route_index();
            let live = meta.reserved == 0 && step.throttle.enabled_route_ids.contains(&route);
            scheduled += usize::from(live);
            let product =
                f32::from_bits(pre[meta.source_neuron as usize]) * f32::from_bits(post[meta.target_neuron as usize]);
            coactive += usize::from(live && product != 0.0);
            let lower = local(receipt.source_to_target_synapses[old as usize]);
            lower_traces += usize::from(f32::from_bits(eligibility[lower]) != 0.0);
            let trace = f32::from_bits(eligibility[meta.eligibility_local_index as usize]);
            reference_traces += usize::from(f32::from_bits(control_pending[id]) != 0.0);
            let changed = fast[id] != old_fast[id];
            assert!(!changed || trace != 0.0, "peer {new} changed without eligibility");
            seen[j] |= trace != 0.0;
            learned[j] |= changed;
            upper_traces += usize::from(trace != 0.0);
            updates += usize::from(changed);
        }
        assert_eq!(updates, result.fast_weights_changed as usize);
        inherited_support += lower_traces;
        let count = |values: &[u32], is_upper| {
            values
                .iter()
                .zip(&reserve)
                .filter(|(bits, high)| **high == is_upper && f32::from_bits(**bits) != 0.0)
                .count()
        };
        eprintln!("tick={} selected={} lanes={lanes:?} inherited_active={} inherited_traces={lower_traces} reserve_pre={} reserve_post={} scheduled={scheduled} coactive={coactive} reference_traces={reference_traces} reserve_traces={upper_traces} updates={updates}",
            before.tick.raw(), step.selection.candidate_index, count(post, false), count(pre, true), count(post, true));
        assert!(scheduled > 0);
        if zero_leak == 2048 {
            assert_eq!(reference_traces, 0);
            assert_eq!((count(pre, true), count(post, true), coactive, upper_traces, updates), (0, 0, 0, 0, 0));
        }
        previous = current;
        before = after;
    }
    let rebuilt = compile();
    assert!(
        rebuilt.phenotype() == brain && rebuilt.strata() == plan.strata() && rebuilt.recruited() == plan.recruited()
    );
    verify_restore(&mut subject, &rebuilt, &age, before.tick);
    let distinct = |flags: &[bool]| flags.iter().filter(|&&flag| flag).count();
    eprintln!(
        "distinct reserve eligible={} updated={} tested={} nonzero_credit_steps={credited}/3",
        distinct(&seen),
        distinct(&learned),
        templates.len()
    );
    assert!(inherited_support > 0, "no inherited recurrent eligibility control");
    assert!(credited > 0, "no measured third-factor support in the observation window");
}
