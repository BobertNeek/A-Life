//! Yoked exposure without credit, then a held-out observation from the same
//! checkpoint with and without a native consolidation. No bank edits.
use super::*;
use alife_core::GpuPressureSample;
use alife_gpu_backend::{
    GpuActivityRestoreInput, GpuActivityRuntimeSnapshot, GpuBrainCheckpointSnapshot, GpuLiveTopologyCheckpointV1,
    GpuPortableActivityRestoreRecord,
};

const EXPERIENCES: usize = 4;
const INTERVENING: usize = 3;

// The neural checkpoint alone does not carry the scheduler's ATP, work
// receipt or dispatch cursor. Restore those too before replaying pressure.
struct Saved {
    end: Tick,
    neural: GpuBrainCheckpointSnapshot,
    topology: GpuLiveTopologyCheckpointV1,
    activity: GpuActivityRuntimeSnapshot,
}

impl Saved {
    fn capture(arm: &mut Residence, end: Tick) -> Self {
        Self {
            end,
            neural: arm.gpu.snapshot_brain(arm.handle, end).unwrap(),
            topology: arm.gpu.checkpoint_live_topology(arm.handle).unwrap(),
            activity: arm.gpu.snapshot_activity_state(arm.handle).unwrap(),
        }
    }

    fn restore(&self, plan: &SelectivePlasticityPlan, age: &DevelopmentState) -> Residence {
        let mut gpu = GpuClosedLoopBackend::new_test_session().unwrap();
        let brain = plan.phenotype();
        let receipt = gpu
            .restore_research_brain_with_topology(
                ID,
                brain.clone(),
                Some(self.topology.v11_checkpoint.clone()),
                GpuBrainRestoreRequest::try_new(self.neural.clone()).unwrap(),
            )
            .unwrap();
        assert!(receipt.pending_eligibility.is_none());
        let handle = receipt.handle;
        gpu.bind_selective_plasticity(handle, plan, age).unwrap();
        let a = self.activity.clone();
        let p = a.pressure.unwrap();
        let t = a.throttle.unwrap();
        let w = a.work.unwrap();
        gpu.restore_activity_state(
            handle,
            GpuActivityRestoreInput {
                next_sequence_cursor: a.next_sequence_cursor,
                checkpoint_tick: self.end.raw(),
                next_completed_gpu_time_ns: a.next_completed_gpu_time_ns,
                brain_atp_q16: a.brain_atp_q16,
                last_world_atp_tick: a.last_world_atp_tick,
                record: Some(GpuPortableActivityRestoreRecord {
                    policy_version: t.policy_version,
                    policy_digest: t.policy_digest,
                    organism_id_raw: p.organism_id_raw,
                    class_id_raw: p.class_id_raw,
                    tick: p.tick,
                    sequence_cursor: p.sequence_cursor,
                    dispatch_generation: p.dispatch_generation,
                    frame_digest: p.frame_digest,
                    source_dispatch_generation: p.source_dispatch_generation,
                    source_frame_digest: p.source_frame_digest,
                    completed_gpu_time_ns: p.completed_gpu_time_ns,
                    queue_depth: p.queue_depth,
                    logical_heap_pressure_q16: p.logical_heap_pressure_q16,
                    brain_atp_fraction_q16: p.brain_atp_fraction_q16,
                    level: t.level,
                    microsteps: t.microsteps,
                    enabled_route_ids: t.enabled_route_ids,
                    route_schedule_digest: t.route_schedule_digest,
                    work: w.counters,
                    neural_cost_q24: w.neural_cost_q24,
                    atp_before_q16: w.atp_before_q16,
                    atp_debit_q16: w.atp_debit_q16,
                    atp_after_q16: w.atp_after_q16,
                }),
            },
        )
        .unwrap();
        assert!(gpu.snapshot_brain(handle, self.end).unwrap() == self.neural);
        assert!(gpu.checkpoint_live_topology(handle).unwrap() == self.topology);
        assert_eq!(gpu.snapshot_activity_state(handle).unwrap(), self.activity);
        Residence { gpu, handle, expression: NeuralReceptorPhenotype::compile(brain).unwrap() }
    }
}

struct Circuit {
    rows: [usize; 2],
    traces: [usize; 2],
    sources: [usize; 2],
    target: usize,
    alpha: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct PeerState {
    fast: [f32; 2],
    eligibility: [f32; 2],
    lifetime: [f32; 2],
}

impl PeerState {
    fn delta(self, prior: Self) -> Self {
        Self {
            fast: [0, 1].map(|j| self.fast[j] - prior.fast[j]),
            eligibility: [0, 1].map(|j| self.eligibility[j] - prior.eligibility[j]),
            lifetime: [0, 1].map(|j| self.lifetime[j] - prior.lifetime[j]),
        }
    }
}

impl Circuit {
    fn read(&self, state: &GpuBrainCheckpointParts) -> PeerState {
        let (fast, lifetime, eligibility) = banks(state);
        PeerState {
            fast: self.rows.map(|i| f32::from_bits(fast[i])),
            eligibility: self.traces.map(|i| f32::from_bits(eligibility[i])),
            lifetime: self.rows.map(|i| f32::from_bits(lifetime[i])),
        }
    }

    // Both physical banks start cold. Check even currently inactive rows.
    fn check_protected(&self, state: &GpuBrainCheckpointParts) {
        for bank in
            [&state.fast_bank_0_bits, &state.fast_bank_1_bits, &state.lifetime_bank_0_bits, &state.lifetime_bank_1_bits]
        {
            for (id, &bits) in bank.iter().enumerate() {
                if !self.rows.contains(&id) {
                    assert_eq!(bits, 0, "protected or unrecruited row {id}");
                }
            }
        }
    }

    fn observe(
        &self,
        arm: &mut Residence,
        fixture: &R86Growth,
        plan: &SelectivePlasticityPlan,
        (before, after): (BiochemistryState, BiochemistryState),
        sequence: Option<ExperienceSequenceId>,
        pressure: Option<GpuPressureSample>,
    ) -> Response {
        let R86Growth { inputs, body, .. } = fixture;
        let brain = plan.phenotype();
        let age = body.development_state_at(before.tick).unwrap();
        arm.gpu.set_developmental_plasticity(arm.handle, &age, inputs.genome().plasticity_parameters()).unwrap();
        let receptors = before.neural_receptor_frame(body).unwrap();
        let (frame, recall) = observation(&before, false);
        let step = if let Some(sample) = pressure {
            arm.gpu.install_recorded_pressure_replay(vec![sample]).unwrap();
            arm.dispatch(&frame, &recall, &receptors)
        } else {
            arm.observe(&frame, &recall, &receptors)
        };
        assert!(plan
            .recruited()
            .iter()
            .all(|&p| step.throttle.enabled_route_ids.contains(&brain.synapses()[p as usize].route_index())));
        let id = step.pending_eligibility.identity();
        let logits = arm.gpu.candidate_logits_for_evidence(arm.handle, &frame, id).unwrap().logits;
        assert_eq!(logits.len(), frame.candidates().len());
        let pending = arm.gpu.snapshot_brain(arm.handle, before.tick).unwrap();
        let pending_digest = pending.canonical_digest();
        let p = pending.into_parts();
        let prior = self.read(&p);
        let staged = if p.active_eligibility_bank == 0 {
            &p.recurrent_eligibility_bank_1_bits
        } else {
            &p.recurrent_eligibility_bank_0_bits
        };
        let staged = self.traces.map(|j| f32::from_bits(staged[j]));
        let credit = sequence.is_some();
        let changed = if let Some(sequence) = sequence {
            let transition = MeasuredPhysiologyTransition::new(before, after).unwrap();
            let patch = seal(brain, body, &frame, &recall, &step, transition, sequence);
            arm.gpu.apply_sealed_outcome(arm.handle, &patch, &receptors).unwrap().fast_weights_changed
        } else {
            arm.gpu.discard_pending_eligibility(arm.handle, id).unwrap();
            0
        };
        let settled = arm.gpu.snapshot_brain(arm.handle, after.tick).unwrap();
        let settled_digest = settled.canonical_digest();
        let s = settled.into_parts();
        self.check_protected(&s);
        let memory = self.read(&s);
        assert_eq!(s.active_activation_side, step.active_activation_side);
        assert!(
            p.activation_a_bits == s.activation_a_bits
                && p.activation_b_bits == s.activation_b_bits
                && p.neuron_homeostasis_bits == s.neuron_homeostasis_bits
        );
        assert_eq!(s.replay_journal_event_count, p.replay_journal_event_count + u32::from(credit));
        assert_eq!(s.active_weight_generation, p.active_weight_generation + u64::from(credit));
        assert_eq!(s.active_eligibility_generation, p.active_eligibility_generation + u64::from(credit));
        assert_eq!(memory.lifetime, prior.lifetime);
        if credit {
            assert_eq!(memory.eligibility, staged);
        } else {
            fn decoder(state: &GpuBrainCheckpointParts) -> &[u32] {
                match state.active_eligibility_bank {
                    0 => &state.decoder_eligibility_bank_0_bits,
                    1 => &state.decoder_eligibility_bank_1_bits,
                    _ => panic!("invalid eligibility bank"),
                }
            }
            assert!(banks(&s) == banks(&p) && decoder(&s) == decoder(&p), "discard changed an active bank");
        }
        let delta = memory.delta(prior);
        assert_eq!(changed as usize, delta.fast.iter().filter(|&&v| v != 0.0).count());
        let effective = [0, 1].map(|j| prior.lifetime[j] + self.alpha[j] * prior.fast[j]);
        let neuron = |n: usize| {
            [
                s.activation_a_bits[n],
                s.activation_b_bits[n],
                s.neuron_homeostasis_bits[2 * n],
                s.neuron_homeostasis_bits[2 * n + 1],
            ]
        };
        let target = neuron(self.target);
        let presynaptic = self.sources.map(|n| f32::from_bits(neuron(n)[1 - s.active_activation_side as usize]));
        let outside = (0..s.activation_a_bits.len()).filter(|&n| n != self.target).map(neuron).collect();
        let response = Response {
            step,
            logits: logits.into_iter().map(f32::to_bits).collect(),
            pending_digest,
            settled_digest,
            target,
            outside,
            effective,
            prior,
            settled: memory,
            topology: arm.gpu.checkpoint_live_topology(arm.handle).unwrap().canonical_digest,
        };
        if pressure.is_none() {
            let drives = before.homeostasis.drives;
            eprintln!(
                "tick={} credit={credit} hunger_fatigue_atp={:?} pre={presynaptic:?} post={} effective={effective:?} staged={staged:?} delta={delta:?} settled={memory:?}",
                before.tick.raw(), [drives.hunger, drives.fatigue, drives.brain_atp], response.output()
            );
        }
        response
    }
}

struct Response {
    step: GpuClosedLoopTick,
    logits: Vec<u32>,
    pending_digest: [u64; 4],
    settled_digest: [u64; 4],
    topology: [u64; 4],
    outside: Vec<[u32; 4]>,
    target: [u32; 4],
    prior: PeerState,
    settled: PeerState,
    effective: [f32; 2],
}

impl Response {
    fn output(&self) -> f32 {
        f32::from_bits(self.target[self.step.active_activation_side as usize])
    }

    fn check_isolation(&self, other: &Self) {
        let (a, b) = (&self.step, &other.step);
        assert_eq!(a.frame_digest, b.frame_digest);
        assert_eq!(a.throttle, b.throttle);
        assert_eq!(a.work, b.work);
        assert_eq!(a.active_activation_side, b.active_activation_side);
        assert_eq!(a.selection, b.selection);
        assert_eq!(a.factorized_motor_candidates, b.factorized_motor_candidates);
        assert_eq!(a.speech_payload, b.speech_payload);
        assert_eq!(self.logits, other.logits);
        assert_eq!(self.topology, other.topology);
        assert!(self.outside == other.outside, "activation or homeostasis changed outside the added target");
    }

    fn check_resume(&self, other: &Self) {
        self.check_isolation(other);
        assert_eq!(self.pending_digest, other.pending_digest);
        assert_eq!(self.settled_digest, other.settled_digest);
        assert_eq!(self.target, other.target);
    }

    fn compare(&self, other: &Self, matched_history: bool, contrast: &str) {
        self.check_isolation(other);
        if matched_history && self.prior.fast == other.prior.fast && self.prior.lifetime == other.prior.lifetime {
            assert_eq!(self.target, other.target, "response differed without a change of input, history or weights");
        }
        let target_delta = [0, 1, 2, 3].map(|i| f32::from_bits(other.target[i]) - f32::from_bits(self.target[i]));
        eprintln!(
            "{contrast} tick={} matched_history={matched_history} state_delta={:?} effective_delta={:?} \
             target_a_b_ema_load_delta={target_delta:?} output_delta={:e} output_bits={:08x}->{:08x}",
            self.step.pressure.tick,
            other.prior.delta(self.prior),
            [0, 1].map(|j| other.effective[j] - self.effective[j]),
            other.output() - self.output(),
            self.output().to_bits(),
            other.output().to_bits()
        );
    }
}

#[test]
fn r86_grounded_recall_after_intervening_frames_and_sleep() {
    let fixture = grounded::isolated_growth();
    let R86Growth { body, growth, topology, .. } = &fixture;
    let plan = fixture.grounded(grounded::INTEROCEPTIVE);
    let rebuilt = fixture.grounded(grounded::INTEROCEPTIVE);
    let brain = plan.phenotype();
    assert!(brain == rebuilt.phenotype() && plan.strata() == rebuilt.strata());
    assert_eq!(plan.recruited(), rebuilt.recruited());
    assert!(growth
        .receipt
        .source_to_target_synapses
        .iter()
        .all(|&i| plan.strata()[i as usize] == PlasticityStratum::Protected));
    let upload = GpuPhenotypeUpload::try_from(brain).unwrap();
    let peers: [u32; 2] = plan.recruited().try_into().unwrap();
    let rows = peers.map(|i| upload.canonical_to_local_synapse[i as usize] as usize);
    let meta = rows.map(|i| upload.synapse_learning_metadata[i]);
    let circuit = Circuit {
        rows,
        traces: meta.map(|m| m.eligibility_local_index as usize),
        sources: meta.map(|m| m.source_neuron as usize),
        target: meta[0].target_neuron as usize,
        alpha: rows.map(|i| upload.alpha[i]),
    };
    assert_eq!(meta[0].target_neuron, meta[1].target_neuron);
    assert_ne!(circuit.sources[0], circuit.sources[1]);
    for ((i, m), id) in rows.into_iter().zip(meta).zip(peers) {
        let row = &brain.synapses()[id as usize];
        assert_eq!((m.source_neuron, m.target_neuron, m.reserved), (row.source(), row.target(), 0));
        assert_eq!(plan.strata()[id as usize], PlasticityStratum::Reserve);
        assert!(upload.alpha[i] > 0.0);
        assert!(!growth.receipt.source_to_target_neurons.contains(&m.source_neuron));
        assert!(!growth.receipt.source_to_target_neurons.contains(&m.target_neuron));
        assert_eq!(upload.genetic_weights[i], 0.0);
        assert!(!upload.replay_capture_local_synapse_ids.contains(&(i as u32)));
    }

    // Precompute one passive body trajectory, including the held-out input.
    // No credit, action, or probe result can modify a later stimulus.
    let delayed = EXPERIENCES + INTERVENING;
    let mut state = BiochemistryState::new(body, Tick::new(1001)).unwrap();
    let mut frames = Vec::new();
    for i in 0..=delayed {
        if i != 0 {
            let tick = Tick::new(1001 + i as u64 * u64::from(state.cadence.metabolism_ticks));
            state = state.advance(tick, BodyEventDelta::zero(), body).unwrap();
        }
        let next = state.advance(Tick::new(state.tick.raw() + 1), BodyEventDelta::zero(), body).unwrap();
        frames.push((state, next));
        state = next;
    }

    let run = |learn: bool| {
        let mut arm = Residence::new(brain, topology);
        let first = frames[0].0.tick;
        arm.gpu.bind_selective_plasticity(arm.handle, &plan, &body.development_state_at(first).unwrap()).unwrap();
        let cold = arm.cold_state(first);
        let hardware = arm.gpu.hardware_receipt();
        eprintln!(
            "learn={learn} {} {} peers={peers:?} local={rows:?} source={:?} target={} alpha={:?}",
            hardware.backend_api, hardware.adapter_name, circuit.sources, circuit.target, circuit.alpha
        );
        let mut results = Vec::new();
        let mut memory = circuit.read(&cold);
        for (i, &frame) in frames[..delayed].iter().enumerate() {
            let credit = (learn && i < EXPERIENCES).then_some(ExperienceSequenceId(i as u64 + 1));
            let response = circuit.observe(&mut arm, &fixture, &plan, frame, credit, None);
            assert_eq!(response.prior, memory);
            memory = response.settled;
            results.push(response);
        }

        let end = frames[delayed - 1].1.tick;
        let age = body.development_state_at(frames[delayed - 1].0.tick).unwrap();
        let saved = Saved::capture(&mut arm, end);
        let probe =
            |arm: &mut Residence, pressure| circuit.observe(arm, &fixture, &plan, frames[delayed], None, pressure);
        let awake = probe(&mut arm, None);
        assert_eq!(awake.prior, memory);
        drop(arm);
        // Replay the pressure of the uninterrupted dispatch, including its
        // source identity. A new backend's local dispatch count starts at zero.
        let pressure = Some(awake.step.pressure);
        let resume = |save: &Saved| probe(&mut save.restore(&rebuilt, &age), pressure);
        awake.check_resume(&resume(&saved));

        // Fork from exactly the same neural state. Only native consolidation
        // may intervene before the same held-out input is dispatched again.
        let mut sleeping = saved.restore(&rebuilt, &age);
        let (batch, request, staged) = crate::sleep::stage_sleep(&mut sleeping.gpu, sleeping.handle, 1);
        assert_eq!(batch.events.len(), if learn { EXPERIENCES } else { 0 });
        let receipt = sleeping.gpu.commit_sleep_consolidation(sleeping.handle, &request, &staged.staged).unwrap();
        assert_eq!(receipt.replay_induced_fast_l1, 0.0, "all captured rows are protected");
        eprintln!("sleep learn={learn} events={} promoted_fast_l1={:e}", batch.events.len(), receipt.promoted_fast_l1);
        let asleep = Saved::capture(&mut sleeping, end);
        assert_eq!(asleep.activity, saved.activity);
        assert!(asleep.topology == saved.topology);
        let a = saved.neural.into_parts();
        let b = asleep.neural.clone().into_parts();
        assert!(
            a.activation_a_bits == b.activation_a_bits
                && a.activation_b_bits == b.activation_b_bits
                && a.neuron_homeostasis_bits == b.neuron_homeostasis_bits
                && a.active_activation_side == b.active_activation_side
        );
        circuit.check_protected(&b);
        assert_eq!(b.active_weight_generation, a.active_weight_generation + 1);
        assert_eq!(b.active_eligibility_generation, a.active_eligibility_generation + 1);
        assert_eq!(b.replay_journal_generation, a.replay_journal_generation + 1);
        assert_eq!(b.replay_journal_event_count, 0);
        assert_eq!(b.replay_journal_cursor, 0);
        for bank in [
            &b.recurrent_eligibility_bank_0_bits,
            &b.recurrent_eligibility_bank_1_bits,
            &b.decoder_eligibility_bank_0_bits,
            &b.decoder_eligibility_bank_1_bits,
        ] {
            assert!(bank.iter().all(|&bits| bits == 0));
        }
        let slept = probe(&mut sleeping, pressure);
        drop(sleeping);
        assert_eq!(slept.prior, circuit.read(&b));
        if !learn {
            assert_eq!(slept.prior, memory);
        }
        slept.check_resume(&resume(&asleep));
        awake.compare(&slept, true, "consolidation");
        eprintln!(
            "fresh continuation matched learn={learn} awake={:016x?} slept={:016x?}",
            awake.settled_digest, slept.settled_digest
        );
        results.extend([awake, slept]);
        results
    };

    let yoked = run(false);
    let learned = run(true);
    assert_eq!(yoked[0].pending_digest, learned[0].pending_digest);
    for (i, (control, exposed)) in yoked.iter().zip(&learned).enumerate() {
        // Both held-out branches start after the final intervening frame.
        // Earlier divergence can carry forward in the target's private state.
        let matched = i == 0 || {
            let previous = i.min(delayed) - 1;
            yoked[previous].target == learned[previous].target
        };
        let contrast = match i {
            n if n < EXPERIENCES => "exposure",
            n if n < delayed => "intervening",
            n if n == delayed => "held-out-awake",
            _ => "held-out-slept",
        };
        control.compare(exposed, matched, contrast);
    }
}
