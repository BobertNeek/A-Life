//! Consolidated hardware GPU contract tests for `alife_gpu_backend`.

mod support;

#[path = "gpu_contracts/checkpoint.rs"]
mod checkpoint;
#[path = "gpu_contracts/plasticity_memory.rs"]
mod plasticity_memory;
#[path = "gpu_contracts/runtime_admission.rs"]
mod runtime_admission;
#[path = "gpu_contracts/sleep.rs"]
mod sleep;
#[path = "gpu_contracts/v11_training.rs"]
mod v11_training;

use alife_core::{
    BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainGenome, BrainPhenotype, Confidence, CreaturePhenotype,
    DecisionSnapshot, DevelopmentState, ExperiencePatch, ExperienceSequenceId, JointMotorCondition,
    JointPhysicalOutcome, MeasuredPhysiologyTransition, NormalizedScalar, OutcomeCreditPacket, PerceptionFrame,
    PhenotypeCompiler, PhysicalActionOutcome, PhysicalContactKind, PostActionOutcome, PreActionSnapshot,
    PredictionTargetReceipt, SemanticStateVector, SensorProfile, SignedValence, Tick, Vec3f,
};
use alife_gpu_backend::{
    GpuBrainHandle, GpuClosedLoopBackend, GpuClosedLoopTick, GpuExactPopulationCapturePollV1,
    GpuExactPopulationCaptureTicketV1, GpuExactPopulationCaptureV1,
};

#[expect(clippy::too_many_arguments, reason = "shared sealed experience fixture across gpu contract tests")]
fn sealed_event_for_tick(
    handle: GpuBrainHandle,
    brain: &BrainPhenotype,
    genome: &BrainGenome,
    development: DevelopmentState,
    physiology: &CreaturePhenotype,
    frame: &PerceptionFrame,
    recall: Option<&alife_core::FinalizedMemoryRecall>,
    tick: &GpuClosedLoopTick,
    sequence_raw: u64,
    succeeded: bool,
    body_event: BodyEventDelta,
) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
    let sequence_id = ExperienceSequenceId(sequence_raw);
    let capacity = BrainCapacityClass::n512();
    assert_eq!(
        (handle.organism_id(), handle.class_id(), handle.phenotype_hash(), genome.id, capacity.id()),
        (frame.organism_id(), brain.brain_class_id(), brain.phenotype_hash(), development.genome_id, handle.class_id())
    );
    let compiled = PhenotypeCompiler::compile(genome, &capacity, &development, brain.sensor_profile()).unwrap();
    assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());
    let selection = tick.selection;
    let command = frame.candidates()[usize::from(selection.candidate_index)]
        .to_command(handle.organism_id(), Confidence::new(selection.confidence.raw()).unwrap())
        .unwrap();
    let selected_action_id = command.action_id;
    let prompted = frame
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|token| token.source_kind == alife_core::UtteranceSourceKind::Player);
    let bundle = alife_core::factorized_motor_bundle_for_candidates(
        handle.organism_id(),
        sequence_id,
        frame.tick(),
        frame,
        tick.factorized_motor_candidates,
        &brain.candidate_decoder().factorized_motor_channels(brain).unwrap(),
        &command,
        selection.candidate_index,
        tick.speech_payload.as_ref(),
        prompted,
    )
    .unwrap();
    tick.pending_eligibility.identity().joint_selection().unwrap().validate_bundle(&bundle).unwrap();
    let pre_action = PreActionSnapshot::from_neural_frame(
        sequence_id,
        handle.class_id(),
        handle.phenotype_hash(),
        genome.id,
        genome.schema_version,
        development,
        frame.clone(),
    )
    .unwrap();
    let mut decision = DecisionSnapshot::from_neural_selection(
        sequence_id,
        handle.phenotype_hash(),
        tick.dispatch_generation,
        tick.active_activation_side,
        frame,
        selection,
        command,
    )
    .unwrap();
    if let Some(recall) = recall {
        decision = decision.with_finalized_memory_recall(frame, recall, selection.candidate_index).unwrap();
    }
    let before = BiochemistryState::new(physiology, frame.tick()).unwrap();
    let receptors = before.neural_receptor_frame(physiology).unwrap();
    assert!(!receptors.activations.is_empty());
    let outcome_tick = Tick::new(frame.tick().raw() + 1);
    let after = before.advance(outcome_tick, body_event, physiology).unwrap();
    let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
    assert_ne!(measured.homeostatic_delta, alife_core::HomeostaticDelta::zero());
    let physical = PhysicalActionOutcome {
        contact: PhysicalContactKind::None,
        target_entity: None,
        displacement: Vec3f::ZERO,
        collision_normal: None,
        energy_cost: NormalizedScalar::ZERO,
    };
    let work = alife_core::CognitiveWorkReceipt::zero();
    let outcome = PostActionOutcome::new(
        handle.organism_id(),
        sequence_id,
        outcome_tick,
        succeeded,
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
    let target = PredictionTargetReceipt::for_successor(
        handle.organism_id(),
        sequence_id,
        selected_action_id,
        frame.tick(),
        frame.frame_digest().0,
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        JointMotorCondition::from_bundle(&bundle).unwrap(),
        SemanticStateVector::new(vec![0.4, 0.3]).unwrap(),
    )
    .unwrap();
    let patch = ExperiencePatch::new_with_decision(
        pre_action,
        decision,
        bundle,
        outcome,
        target,
        work,
        alife_core::CognitiveContextFrame::empty(handle.organism_id(), sequence_id, frame.tick()).unwrap(),
    )
    .unwrap();
    OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
    (patch, receptors)
}

fn sealed_reward(
    handle: GpuBrainHandle,
    brain: &BrainPhenotype,
    physiology: &CreaturePhenotype,
    frame: &PerceptionFrame,
    tick: &GpuClosedLoopTick,
    sequence_raw: u64,
    body_event: BodyEventDelta,
) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
    let (genome, development, _) = support::controlled_learning_fixture(1.0);
    let (patch, receptors) = sealed_event_for_tick(
        handle,
        brain,
        &genome,
        development,
        physiology,
        frame,
        None,
        tick,
        sequence_raw,
        true,
        body_event,
    );
    let credit =
        OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
    if body_event.damage > 0.0 {
        assert!(credit.modulator().pain() > 0.0 || credit.modulator().homeostatic_improvement() < 0.0);
    } else {
        assert!(credit.modulator().homeostatic_improvement() > 0.0);
    }
    (patch, receptors)
}

fn discard_tick(backend: &mut GpuClosedLoopBackend, tick: &GpuClosedLoopTick) {
    let receipt = backend
        .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
        .expect("non-learning fixture explicitly discards staged eligibility");
    assert_eq!(
        receipt.discarded_staging_generation,
        tick.pending_eligibility.identity().staging_eligibility_generation()
    );
}

fn poll_capture_until_done(
    backend: &mut GpuClosedLoopBackend,
    ticket: &mut GpuExactPopulationCaptureTicketV1,
) -> GpuExactPopulationCapturePollV1 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        match backend.poll_exact_population_capture(ticket).unwrap() {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            other => return other,
        }
    }
}

fn poll_capture_ready(
    backend: &mut GpuClosedLoopBackend,
    ticket: &mut GpuExactPopulationCaptureTicketV1,
) -> GpuExactPopulationCaptureV1 {
    match poll_capture_until_done(backend, ticket) {
        GpuExactPopulationCapturePollV1::Ready(capture) => capture,
        other => panic!("exact population capture did not become ready: {other:?}"),
    }
}

fn learned_n512(
    organism_raw: u64,
    tick_raw: u64,
) -> (GpuClosedLoopBackend, GpuBrainHandle, BrainPhenotype, CreaturePhenotype, GpuClosedLoopTick) {
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
    let handle = backend.insert_brain(alife_core::OrganismId(organism_raw), phenotype.clone()).unwrap();
    let physiology = support::test_physiology(organism_raw, &phenotype).unwrap();
    let source = support::perception_frame_for_profile_at_tick(
        organism_raw,
        tick_raw,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (frame, tick) = support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &source).unwrap();
    let (patch, receptors) = sealed_reward(
        handle,
        &phenotype,
        &physiology,
        &frame,
        &tick,
        1,
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
    );
    let receipt = backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
    assert!(receipt.fast_weights_changed > 0);
    (backend, handle, phenotype, physiology, tick)
}

fn build_full_pressure(
    backend: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    final_frame: &PerceptionFrame,
    dispatch_generation: u64,
    prior: Option<(u64, [u64; 4])>,
) -> alife_core::GpuPressureSample {
    let activity = backend.snapshot_activity_state(handle).unwrap();
    let (source_dispatch_generation, source_frame_digest) = prior.unwrap_or((0, [0; 4]));
    alife_core::GpuPressureSample::try_new(
        backend.activity_policy(),
        alife_core::GpuPressureSampleInput {
            identity: alife_core::BrainDispatchIdentity {
                organism_id_raw: handle.organism_id().raw(),
                tick: final_frame.tick().raw(),
                class_id_raw: handle.class_id().raw(),
                handle_slot: handle.slot(),
                handle_generation: handle.generation(),
                sequence_cursor: activity.next_sequence_cursor,
                dispatch_generation,
                frame_digest: final_frame.frame_digest().0,
            },
            source_dispatch_generation,
            source_frame_digest,
            completed_gpu_time_ns: 0,
            queue_depth: 0,
            logical_heap_used: backend.admission_receipt().logical_committed_bytes,
            logical_heap_capacity: backend.runtime_budget().logical_neural_heap_budget_bytes,
            brain_atp_remaining_q16: activity.brain_atp_q16,
            brain_atp_capacity_q16: alife_core::BRAIN_ATP_Q16_MAX,
        },
    )
    .unwrap()
}

fn install_single_recorded_pressure(
    backend: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    final_frame: &PerceptionFrame,
    snapshot_tick: Tick,
    prior: Option<&GpuClosedLoopTick>,
) {
    let checkpoint = backend.snapshot_brain(handle, snapshot_tick).unwrap().into_parts();
    let sample = build_full_pressure(
        backend,
        handle,
        final_frame,
        checkpoint.logical_dispatch_generation + 1,
        prior.map(|tick| (tick.dispatch_generation, tick.frame_digest.0)),
    );
    backend.install_recorded_pressure_replay(vec![sample]).unwrap();
}

fn matched_chemistry_tick(
    backend: &mut GpuClosedLoopBackend,
    rows: &[(GpuBrainHandle, &BrainPhenotype, &CreaturePhenotype, &PerceptionFrame)],
) -> Result<Vec<(PerceptionFrame, GpuClosedLoopTick)>, alife_core::ContractError> {
    if rows.is_empty() {
        return Err(alife_core::ContractError::InvalidDecisionEvidence);
    }
    let final_frames = rows.iter().map(|(_, _, _, source)| support::empty_recall(source).0).collect::<Vec<_>>();
    if final_frames.iter().any(|frame| frame.tick() != final_frames[0].tick()) {
        return Err(alife_core::ContractError::InvalidDecisionEvidence);
    }
    let completed_dispatches = backend.runtime_counters_for_test().0;
    let dispatch_generation = completed_dispatches + 1;
    let expected_resident_dispatch = if completed_dispatches == 0 { dispatch_generation } else { completed_dispatches };
    let pressures = rows
        .iter()
        .zip(&final_frames)
        .map(|(&(handle, _, _, _), final_frame)| {
            let activity = backend.snapshot_activity_state(handle).unwrap();
            let checkpoint = backend.snapshot_brain(handle, final_frames[0].tick()).unwrap().into_parts();
            assert_eq!(
                checkpoint.logical_dispatch_generation, expected_resident_dispatch,
                "pressure fixture must use the resident logical dispatch identity"
            );
            build_full_pressure(
                backend,
                handle,
                final_frame,
                dispatch_generation,
                activity.pressure.map(|p| (p.dispatch_generation, p.frame_digest)),
            )
        })
        .collect();
    backend.install_recorded_pressure_replay(pressures).unwrap();
    let result = support::tick_chemistry_batch(backend, rows)?;
    if result.len() != rows.len() {
        return Err(alife_core::ContractError::InvalidDecisionEvidence);
    }
    for (index, (frame, tick)) in result.iter().enumerate() {
        assert_eq!(
            (
                frame.frame_digest(),
                tick.pressure.dispatch_generation,
                tick.pressure.frame_digest,
                tick.throttle.level,
                tick.pressure.completed_gpu_time_ns,
                tick.pressure.queue_depth,
                tick.throttle.microsteps,
            ),
            (
                final_frames[index].frame_digest(),
                dispatch_generation,
                final_frames[index].frame_digest().0,
                alife_core::NeuralThrottleLevel::Full,
                0,
                0,
                result[0].1.throttle.microsteps,
            )
        );
        assert_eq!(tick.throttle.enabled_route_ids, result[0].1.throttle.enabled_route_ids);
    }
    Ok(result)
}
