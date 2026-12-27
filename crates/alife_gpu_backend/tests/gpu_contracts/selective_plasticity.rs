//! Matched native GPU controls. The R86 trace is also run without the research feature.
use alife_core::{
    dendritic::InheritedNeuralWiring, BodyEventDelta, BrainCapacityClass, BrainPhenotype, CanonicalDigestBuilder,
    CreatureGenome, CreaturePhenotype, OrganismId, PhenotypeCompiler, PhenotypeCompilerInputs, SensorProfile, Tick,
};
use alife_gpu_backend::GpuClosedLoopBackend;

use crate::{sealed_reward_for_development, sleep::stage_sleep, support};

#[cfg(feature = "n4096-selective-plasticity")]
#[path = "selective_growth.rs"]
mod growth;

#[cfg(feature = "n4096-selective-plasticity")]
#[path = "selective_natural.rs"]
mod natural;

fn r86_germline() -> (PhenotypeCompilerInputs, InheritedNeuralWiring, CreaturePhenotype) {
    let base: PhenotypeCompilerInputs =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/compiler-inputs.json"))
            .unwrap();
    let mut donor: CreatureGenome =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/donor-genome.json"))
            .unwrap();
    let wiring: InheritedNeuralWiring =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/inherited-wiring.json"))
            .unwrap();
    assert_eq!(donor.express().unwrap().brain_genome, *base.genome());
    assert_eq!(wiring.dendritic_branches.branches().len(), 512);
    assert_eq!(wiring.vnext_sparse_edges.len(), 18);
    donor.brain.construction.n2048_germline_branches = Some(512);
    donor.brain.construction.inherited_wiring = Some(wiring.clone().into());
    let physiology = donor.bind_newborn_foundation().unwrap().express().unwrap();
    (base, wiring, physiology)
}

fn r86() -> (PhenotypeCompilerInputs, BrainPhenotype, CreaturePhenotype) {
    let (base, _, physiology) = r86_germline();
    let capacity = BrainCapacityClass::n2048();
    let inputs = PhenotypeCompilerInputs::try_new_with_n2048_candidate(
        physiology.brain_genome.clone(),
        &capacity,
        base.development().clone(),
        base.sensor_profile(),
        base.n2048_candidate_asset().unwrap().clone(),
    )
    .unwrap();
    let brain = PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap();
    assert_eq!(brain.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
    assert_eq!(brain.synapses().len(), 32_768);
    (inputs, brain, physiology)
}

// Grounded terrain rejects synthetic Inspect features with no observation.
// Use the same intrinsic, unscored action basis as an ordinary terrain frame.
fn terrain_frame(id: OrganismId, time: u64) -> alife_core::PerceptionFrame {
    use alife_core::{
        ActionCandidate, ActionKind, ActionTarget, BodySnapshot, CandidateActionFamily, CandidateFeatureVector,
        CandidateObservationRef, Confidence, DurationTicks, HomeostaticSnapshot, NormalizedScalar, PerceptionFrame,
        Pose, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Vec3f, Velocity,
    };
    let tick = Tick::new(time);
    let profile = SensorProfile::GroundedTerrainVisionV1;
    let mut channels = SensoryChannels::ZERO;
    channels.auditory_acoustic[0] = 0.5;
    channels.novelty_signal = NormalizedScalar::new(0.6).unwrap();
    let candidates = [
        (ActionKind::Idle, CandidateActionFamily::Idle),
        (ActionKind::Move, CandidateActionFamily::Approach),
        (ActionKind::Interact, CandidateActionFamily::Contact),
        (ActionKind::Rest, CandidateActionFamily::Rest),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (kind, family))| {
        ActionCandidate::new(
            index as u16,
            kind.canonical_id(),
            kind,
            family,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero().with_intrinsic_action_basis(kind),
            Confidence::new(1.0).unwrap(),
            NormalizedScalar::ZERO,
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap()
    })
    .collect();
    PerceptionFrame::new(
        id,
        tick,
        profile,
        SensorySnapshot::new(id, tick, Vec3f::ZERO, channels, Default::default()).unwrap(),
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick).unwrap(),
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn selector_memory_probe_binds_nonzero_joint_candidates_to_their_own_r86_rows() {
    use alife_gpu_backend::{GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuSelectorMemoryRequest};

    let (_, brain, body) = r86();
    let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
    let rows = [86, 87, 88].map(|id| {
        let handle = backend.insert_brain(OrganismId(id), brain.clone()).unwrap();
        let (frame, recall) = support::empty_recall(&terrain_frame(OrganismId(id), 2));
        let upload = backend.prepare_memory_context_upload(handle, &frame, &recall).unwrap();
        let upload = support::bind_chemistry_receptor_effects(upload, &brain, &body, frame.tick()).unwrap();
        (handle, frame, upload)
    });
    let pressures = rows.iter().map(|(handle, frame, _)| (*handle, frame)).collect::<Vec<_>>();
    crate::install_full_recorded_pressures(&mut backend, &pressures, Tick::new(2), 1);
    let batch = GpuClosedLoopMemoryBatchInput::try_new(
        rows.iter()
            .map(|(handle, frame, upload)| GpuClosedLoopMemoryTickInput::try_new(*handle, frame, upload).unwrap())
            .collect(),
    )
    .unwrap();
    // A nonzero reference exercises the cold R86 weights. It exists only
    // in the passive projection, never in the empty recall sent to WGSL.
    let baseline = [0.125, 0.0, 0.375, -0.5];
    let request = |row: usize, candidate_index| {
        Some(GpuSelectorMemoryRequest {
            frame_digest: rows[row].1.frame_digest(),
            candidate_index,
            weighted_family_before: baseline,
            weighted_family_after: [0.0; 4],
        })
    };
    // Row 1 deliberately presents row 0's digest. Preserve the whole batch.
    let requests = vec![request(0, 1), request(0, 2), request(2, 3)];
    let (ticks, observations) = backend.tick_memory_batch_with_selector_memory_probe(&batch, &[0], requests).unwrap();
    assert_eq!(backend.runtime_counters_for_test(), (1, 3, 3));
    assert!(observations[1].is_none());
    let layout = alife_gpu_backend::GpuPhenotypeUpload::try_from(&brain).unwrap();
    for (row, candidate) in [(0, 1_u16), (2, 3_u16)] {
        let probe = observations[row].as_ref().unwrap();
        let tick = &ticks[row];
        let action = &rows[row].1.candidates()[usize::from(candidate)];
        assert_eq!(probe.candidate_index, candidate);
        assert_eq!(probe.action_id, action.action_id.raw());
        assert_eq!(probe.family, u32::from(action.family.raw()));
        assert_eq!(probe.gpu_weighted_family, [0.0; 4]);
        let estimate = probe.projected_memory.as_ref().unwrap();
        let mut expected = 0.0;
        for meta in &layout.decoder_eligibility_metadata {
            if meta.decoder_head == alife_core::DecoderHeadKind::MemoryContext.raw()
                && meta.family == probe.family
                && (32..36).contains(&meta.input_lane)
            {
                expected +=
                    baseline[(meta.input_lane - 32) as usize] * layout.genetic_weights[meta.global_synapse_id as usize];
            }
        }
        assert_eq!(estimate.raw_before, expected);
        assert_eq!(estimate.raw_after, 0.0);
        assert_eq!(estimate.clamped_delta, -expected.clamp(-estimate.max_gain, estimate.max_gain));
        let joint = tick.pending_eligibility.identity().joint_selection().unwrap();
        let slot = joint.candidate_slots().iter().position(|&value| value == candidate + 1);
        assert_eq!(probe.selected_slots.as_deref(), Some(slot.as_slice()));
        assert_eq!(probe.selected_for_eligibility, slot.is_some());
        assert_eq!(probe.family_eligibility.staged_nonzero, [0; 4]);
    }
    for tick in ticks {
        backend.discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity()).unwrap();
    }
}

#[test]
fn r86_waking_and_sleep_trace() {
    let (inputs, brain, physiology) = r86();
    let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
    let hardware = backend.hardware_receipt();
    eprintln!("native {} {}", hardware.backend_api, hardware.adapter_name);
    let handle = backend.insert_brain(OrganismId(86), brain.clone()).unwrap();
    let mut trace = CanonicalDigestBuilder::new(b"qualia.r86.wake-sleep-test.v1");
    for word in brain.phenotype_hash().0 {
        trace.write_u64(word);
    }
    for sequence in 1..=3 {
        let age = physiology.development_state_at(Tick::new(sequence * 2)).unwrap();
        backend.set_developmental_plasticity(handle, &age, inputs.genome().plasticity_parameters()).unwrap();
        let source = terrain_frame(handle.organism_id(), sequence * 2);
        let (final_frame, _) = support::empty_recall(&source);
        let generation = backend.runtime_counters_for_test().0 + 1;
        crate::install_full_recorded_pressures(&mut backend, &[(handle, &final_frame)], source.tick(), generation);
        let (frame, tick) = support::tick_with_receptors(&mut backend, handle, &brain, &physiology, &source).unwrap();
        assert_eq!(tick.throttle.level, alife_core::NeuralThrottleLevel::Full);
        trace.write_u16(tick.selection.candidate_index);
        trace.write_u32(tick.selection.logit.to_bits());
        for candidate in tick.factorized_motor_candidates {
            trace.write_u16(candidate);
        }
        for logit in
            backend.candidate_logits_for_evidence(handle, &frame, tick.pending_eligibility.identity()).unwrap().logits
        {
            trace.write_u32(logit.to_bits());
        }
        let (patch, receptors) = sealed_reward_for_development(
            handle,
            &brain,
            inputs.genome(),
            age,
            &physiology,
            &frame,
            &tick,
            sequence,
            BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
        );
        let receipt = backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
        trace.write_u32(receipt.fast_weights_changed);
        trace.write_u32(receipt.max_abs_delta.to_bits());
        for word in backend.plasticity_probe_for_test(handle).unwrap().active_fast {
            trace.write_u32(word);
        }
    }
    let (_, request, staged) = stage_sleep(&mut backend, handle, 1);
    let receipt = backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap();
    trace.write_u32(receipt.promoted_fast_l1.to_bits());
    trace.write_u32(receipt.replay_induced_fast_l1.to_bits());
    let probe = backend.plasticity_probe_for_test(handle).unwrap();
    for word in probe.active_fast.iter().chain(&probe.active_lifetime) {
        trace.write_u32(*word);
    }
    assert!(probe.active_lifetime.iter().any(|&bits| bits != 0));
    let checkpoint = backend.snapshot_brain(handle, Tick::new(8)).unwrap();
    let digest = checkpoint.canonical_digest();
    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let restore = restored
        .restore_brain(OrganismId(86), brain, alife_gpu_backend::GpuBrainRestoreRequest::try_new(checkpoint).unwrap())
        .unwrap();
    assert_eq!(digest, restore.checkpoint_digest);
    let round_trip = restored.plasticity_probe_for_test(restore.handle).unwrap();
    assert_eq!(probe.active_fast, round_trip.active_fast);
    assert_eq!(probe.active_lifetime, round_trip.active_lifetime);
    eprintln!("R86 waking and sleep trace {:016x?}, checkpoint {digest:016x?}", trace.finish256());
}
