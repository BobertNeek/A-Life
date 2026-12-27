//! Detached observations of the R86 body's own metabolic transitions.
//! The GPU selects a command. There is no world executor or action reward.

use super::*;
use alife_core::phenotype::selective_plasticity::ReserveInput;

#[derive(Debug, Clone, Copy)]
struct Reading {
    pre: f32,
    post: f32,
    trace: f32,
    delta: f32,
}

fn check_banks(previous: &GpuBrainCheckpointParts, current: &GpuBrainCheckpointParts, peers: &[usize]) {
    assert!(current.lifetime_bank_0_bits == previous.lifetime_bank_0_bits);
    assert!(current.lifetime_bank_1_bits == previous.lifetime_bank_1_bits);
    for (old, new) in [
        (&previous.fast_bank_0_bits, &current.fast_bank_0_bits),
        (&previous.fast_bank_1_bits, &current.fast_bank_1_bits),
    ] {
        assert_eq!(old.len(), new.len());
        for (id, (before, after)) in old.iter().zip(new).enumerate() {
            if !peers.contains(&id) {
                assert_eq!(before, after, "protected or unrecruited GPU row {id}");
            }
        }
    }
}

#[test]
fn r86_grounded_reserve_native_credit_and_restore() {
    let (inputs, wiring, body) = r86_germline();
    let source = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
    let growth = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
    let anchors = &growth.receipt.source_to_target_neurons;
    let topology = GpuV11CausalState::from_germline(
        &source,
        wiring.dendritic_branches,
        wiring.vnext_config,
        wiring.vnext_sparse_edges,
    )
    .unwrap()
    .checkpoint()
    .transport_growth_topology(anchors, growth.phenotype.neuron_count())
    .unwrap();
    let inherited = |id: u32| anchors.contains(&id);
    assert!(topology
        .dendritic_branches
        .branches()
        .iter()
        .all(|branch| { inherited(branch.target) && branch.inputs.iter().all(|input| inherited(input.source)) }));
    assert!(topology.vnext_sparse_edges.iter().all(|edge| inherited(edge.source) && inherited(edge.target)));
    assert!(topology.sparse_spans.is_empty());

    // Certified homeostatic coordinates, checked with the source encoder in
    // alife_core. Hunger and fatigue converge on a cell also reached by ATP.
    let templates = [6656, 6704];
    let dormant =
        SelectivePlasticityPlan::compile(&source, &inputs, &growth, SourceProtection::AllInherited, None, &templates)
            .unwrap();
    let compile = |mode| {
        SelectivePlasticityPlan::compile_grounded_reserve(&source, &inputs, &growth, None, &templates, mode).unwrap()
    };
    let gain = compile(ReserveInput::GainOnlyControl);
    let mode = ReserveInput::Interoceptive { postsynaptic_lane: 6 };
    let grounded = compile(mode);
    let peers = grounded.recruited();
    assert_eq!(peers, gain.recruited());
    assert_eq!(peers, dormant.recruited());
    let original = GpuPhenotypeUpload::try_from(&growth.phenotype).unwrap();
    let local = |id: u32| original.canonical_to_local_synapse[id as usize] as usize;
    let ids = [local(peers[0]), local(peers[1])];
    assert_ne!(ids[0], ids[1]);
    for &id in &growth.receipt.source_to_target_synapses {
        assert_eq!(grounded.strata()[id as usize], PlasticityStratum::Protected);
        assert!(!ids.contains(&local(id)));
    }

    // Run sequentially so only one full GPU residence is needed per arm.
    let run = |label: &str, plan: Option<&SelectivePlasticityPlan>| {
        let brain = plan.map_or(&growth.phenotype, SelectivePlasticityPlan::phenotype);
        let upload = GpuPhenotypeUpload::try_from(brain).unwrap();
        assert!(original.canonical_to_local_synapse == upload.canonical_to_local_synapse);
        assert!(original.genetic_weights == upload.genetic_weights);
        let driven = brain.phenotype_hash() == grounded.phenotype().phenotype_hash();
        let extra = upload.encoder_assignments.iter().filter(|a| !inherited(a.target_neuron)).count();
        assert_eq!(extra, if driven { 3 } else { 0 });
        assert_eq!(upload.encoder_assignments.len(), original.encoder_assignments.len() + extra);
        let mut arm = Residence::new(brain, &topology);
        let mut before = BiochemistryState::new(&body, Tick::new(1001)).unwrap();
        let mut age = body.development_state_at(before.tick).unwrap();
        if let Some(plan) = plan {
            if driven {
                assert!(arm.gpu.bind_selective_plasticity(arm.handle, &gain, &age).is_err());
            }
            arm.gpu.bind_selective_plasticity(arm.handle, plan, &age).unwrap();
        }
        let mut previous = arm.gpu.snapshot_brain(arm.handle, before.tick).unwrap().into_parts();
        for bank in [
            &previous.fast_bank_0_bits,
            &previous.fast_bank_1_bits,
            &previous.lifetime_bank_0_bits,
            &previous.lifetime_bank_1_bits,
            &previous.recurrent_eligibility_bank_0_bits,
            &previous.recurrent_eligibility_bank_1_bits,
            &previous.decoder_eligibility_bank_0_bits,
            &previous.decoder_eligibility_bank_1_bits,
            &previous.activation_a_bits,
            &previous.activation_b_bits,
        ] {
            assert!(bank.iter().all(|&bits| f32::from_bits(bits) == 0.0));
        }
        let hardware = arm.gpu.hardware_receipt();
        eprintln!("{label} {} {} peers={peers:?} local={ids:?}", hardware.backend_api, hardware.adapter_name);
        let mut outputs = Vec::new();
        let mut readings = Vec::new();
        for i in 0..4_u64 {
            if i > 0 {
                let tick = Tick::new(1001 + i * u64::from(before.cadence.metabolism_ticks));
                before = before.advance(tick, BodyEventDelta::zero(), &body).unwrap();
            }
            age = body.development_state_at(before.tick).unwrap();
            arm.gpu.set_developmental_plasticity(arm.handle, &age, inputs.genome().plasticity_parameters()).unwrap();
            let receptors = before.neural_receptor_frame(&body).unwrap();
            let (frame, recall) = observation(&before, false);
            let step = arm.observe(&frame, &recall, &receptors);
            let pending = step.pending_eligibility.identity();
            let logits = arm.gpu.candidate_logits_for_evidence(arm.handle, &frame, pending).unwrap().logits;
            assert_eq!(logits.len(), frame.candidates().len());
            let after = before.advance(Tick::new(before.tick.raw() + 1), BodyEventDelta::zero(), &body).unwrap();
            if plan.is_some() {
                let transition = MeasuredPhysiologyTransition::new(before, after).unwrap();
                let patch = seal(brain, &body, &frame, &recall, &step, transition, ExperienceSequenceId(i + 1));
                let credit = OutcomeCreditPacket::from_sealed_patch(&patch)
                    .unwrap()
                    .with_biochemical_receptors(&receptors)
                    .unwrap()
                    .modulator()
                    .frame();
                let result = arm.gpu.apply_sealed_outcome(arm.handle, &patch, &receptors).unwrap();
                let current = arm.gpu.snapshot_brain(arm.handle, after.tick).unwrap().into_parts();
                check_banks(&previous, &current, &ids);
                assert_eq!(current.replay_journal_event_count, i as u32 + 1);
                assert_eq!(current.active_eligibility_generation, previous.active_eligibility_generation + 1);
                assert_eq!(current.active_activation_side, step.active_activation_side);
                let (pre, post) = if current.active_activation_side == 0 {
                    (&current.activation_b_bits, &current.activation_a_bits)
                } else {
                    (&current.activation_a_bits, &current.activation_b_bits)
                };
                let (old, _, _) = banks(&previous);
                let (fast, _, traces) = banks(&current);
                let mut changes = 0;
                let sample = [0, 1].map(|j| {
                    let id = ids[j];
                    let row = &brain.synapses()[peers[j] as usize];
                    let meta = &upload.synapse_learning_metadata[id];
                    assert_eq!((meta.source_neuron, meta.target_neuron), (row.source(), row.target()));
                    assert!(!inherited(row.source()) && !inherited(row.target()));
                    assert!(meta.reserved == 0 && step.throttle.enabled_route_ids.contains(&row.route_index()));
                    let receptor = &brain.plasticity_receptors()[row.receptor_index() as usize];
                    let projected = receptor.receptor_profile().project(&credit).unwrap();
                    let reading = Reading {
                        pre: f32::from_bits(pre[meta.source_neuron as usize]),
                        post: f32::from_bits(post[meta.target_neuron as usize]),
                        trace: f32::from_bits(traces[meta.eligibility_local_index as usize]),
                        delta: f32::from_bits(fast[id]) - f32::from_bits(old[id]),
                    };
                    assert!([reading.pre, reading.post, reading.trace, reading.delta].into_iter().all(f32::is_finite));
                    if reading.delta != 0.0 {
                        assert!(reading.trace != 0.0 && projected != 0.0);
                        changes += 1;
                    }
                    eprintln!("{label} tick={} peer={} drives={:?} credit={:?} projected={projected} coactivity={} {reading:?}",
                        before.tick.raw(), peers[j], before.homeostasis.drives.to_array(), credit.lanes(), reading.pre * reading.post);
                    reading
                });
                assert_eq!(changes, result.fast_weights_changed as usize);
                readings.push(sample);
                previous = current;
            } else {
                arm.gpu.discard_pending_eligibility(arm.handle, pending).unwrap();
                let current = arm.gpu.snapshot_brain(arm.handle, after.tick).unwrap().into_parts();
                check_banks(&previous, &current, &[]);
                previous = current;
            }
            let lower = anchors
                .iter()
                .map(|&n| {
                    let n = n as usize;
                    [previous.activation_a_bits[n], previous.activation_b_bits[n]]
                })
                .collect::<Vec<_>>();
            outputs.push((
                step.frame_digest,
                step.throttle.enabled_route_ids,
                step.throttle.microsteps,
                step.active_activation_side,
                step.selection.candidate_index,
                step.selection.logit.to_bits(),
                step.factorized_motor_candidates,
                logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                lower,
            ));
            before = after;
        }
        (outputs, readings, arm, age, before.tick)
    };

    let (reference, _, _, _, _) = run("migration", None);
    let (inactive, zero, _, _, _) = run("receptors", Some(&dormant));
    let (chemical, gain_only, _, _, _) = run("gain-only", Some(&gain));
    let (observed, driven, mut subject, age, end) = run("grounded", Some(&grounded));
    assert!(
        reference == inactive && reference == chemical && reference == observed,
        "inherited activations, scheduling, selection or candidate logit bits changed"
    );
    assert!(zero.iter().flatten().all(|r| r.pre == 0.0 && r.post == 0.0 && r.trace == 0.0 && r.delta == 0.0));
    let rebuilt = compile(mode);
    assert!(grounded.phenotype() == rebuilt.phenotype());
    assert!(grounded.strata() == rebuilt.strata());
    assert_eq!(grounded.recruited(), rebuilt.recruited());
    verify_restore(&mut subject, &rebuilt, &age, end);
    for j in 0..2 {
        let supported = driven
            .iter()
            .zip(&gain_only)
            .filter(|(a, b)| {
                let (a, b) = (a[j], b[j]);
                a.pre * a.post != 0.0
                    && a.trace != 0.0
                    && a.delta != 0.0
                    && a.pre != b.pre
                    && a.post != b.post
                    && a.trace != b.trace
                    && a.delta != b.delta
            })
            .count();
        eprintln!(
            "body-only peer={} distinct from gain-only with coactivity, trace and update={supported}/4",
            peers[j]
        );
        assert!(supported >= 2, "insufficient repeated native credit on peer {}", peers[j]);
    }
}
