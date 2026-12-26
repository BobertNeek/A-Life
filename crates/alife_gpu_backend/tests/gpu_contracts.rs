//! Consolidated hardware GPU contract tests for `alife_gpu_backend`.

mod support;

#[path = "gpu_contracts/checkpoint.rs"]
mod checkpoint;
#[path = "gpu_contracts/plasticity_memory.rs"]
mod plasticity_memory;
#[path = "gpu_contracts/research_drive_memory.rs"]
mod research_drive_memory;
#[path = "gpu_contracts/runtime_admission.rs"]
mod runtime_admission;
#[path = "gpu_contracts/selective_plasticity.rs"]
mod selective_plasticity;
#[path = "gpu_contracts/sleep.rs"]
mod sleep;
#[path = "gpu_contracts/v11_training.rs"]
mod v11_training;

use alife_core::{
    AlphaMask, BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainGenome, Confidence, DecisionSnapshot,
    DevelopmentState, ExperiencePatch, ExperienceSequenceId, JointMotorCondition, JointPhysicalOutcome,
    MeasuredPhysiologyTransition, NeuralActionSelection, NormalizedScalar, OutcomeCreditPacket, PhenotypeCompiler,
    PhysicalActionOutcome, PhysicalContactKind, PlasticityGenomeParameters, PostActionOutcome, PreActionSnapshot,
    PredictionTargetReceipt, SemanticStateVector, SignedValence, Tick, Vec3f,
};
use alife_gpu_backend::GpuClosedLoopBackend;

fn sealed_reward(
    handle: alife_gpu_backend::GpuBrainHandle,
    brain: &alife_core::BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    frame: &alife_core::PerceptionFrame,
    tick: &alife_gpu_backend::GpuClosedLoopTick,
    sequence_raw: u64,
    body_event: BodyEventDelta,
) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
    assert_eq!(handle.class_id(), brain.brain_class_id());

    let capacity = BrainCapacityClass::n512();
    assert_eq!(capacity.id(), handle.class_id());
    let parameters =
        PlasticityGenomeParameters::try_new_v1(0.95, 1.0, 0.0, 0.25, 1.0, -2.0, 2.0, 0.5, 4.0, 0.5).unwrap();
    let mut genome = BrainGenome::scaffold(42, handle.class_id()).with_plasticity_parameters(parameters).unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let compiled = PhenotypeCompiler::compile(&genome, &capacity, &development, brain.sensor_profile()).unwrap();
    assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());
    sealed_reward_for_development(
        handle,
        brain,
        &genome,
        development,
        physiology,
        frame,
        tick,
        sequence_raw,
        body_event,
    )
}

#[expect(clippy::too_many_arguments, reason = "the same sealed experience fixture serves compiled and grown brains")]
fn sealed_reward_for_development(
    handle: alife_gpu_backend::GpuBrainHandle,
    brain: &alife_core::BrainPhenotype,
    genome: &BrainGenome,
    development: DevelopmentState,
    physiology: &alife_core::CreaturePhenotype,
    frame: &alife_core::PerceptionFrame,
    tick: &alife_gpu_backend::GpuClosedLoopTick,
    sequence_raw: u64,
    body_event: BodyEventDelta,
) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
    let sequence_id = ExperienceSequenceId(sequence_raw);
    assert_eq!(handle.organism_id(), frame.organism_id());
    assert_eq!(handle.phenotype_hash(), brain.phenotype_hash());
    assert_eq!(genome.id, development.genome_id);
    let selection = NeuralActionSelection {
        candidate_index: tick.selection.candidate_index,
        logit: tick.selection.logit,
        confidence: tick.selection.confidence,
        active_tiles: tick.selection.active_tiles,
        active_synapses: tick.selection.active_synapses,
    };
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
    let decision = DecisionSnapshot::from_neural_selection(
        sequence_id,
        handle.phenotype_hash(),
        tick.dispatch_generation,
        tick.active_activation_side,
        frame,
        selection,
        command,
    )
    .unwrap();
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
        true,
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
    let patch = ExperiencePatch::new_v11_with_decision(
        pre_action,
        decision,
        bundle,
        outcome,
        target,
        work,
        alife_core::CognitiveContextFrame::empty(handle.organism_id(), sequence_id, frame.tick()).unwrap(),
    )
    .unwrap();
    let credit =
        OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
    if body_event.damage > 0.0 {
        assert!(credit.modulator().pain() > 0.0 || credit.modulator().homeostatic_improvement() < 0.0);
    } else {
        assert!(credit.modulator().homeostatic_improvement() > 0.0);
    }
    (patch, receptors)
}

fn install_full_recorded_pressures(
    backend: &mut GpuClosedLoopBackend,
    rows: &[(alife_gpu_backend::GpuBrainHandle, &alife_core::PerceptionFrame)],
    snapshot_tick: Tick,
    dispatch_generation: u64,
) {
    let completed_dispatches = backend.runtime_counters_for_test().0;
    let expected_resident_dispatch =
        if completed_dispatches == 0 { dispatch_generation } else { dispatch_generation - 1 };
    let logical_heap_used = backend.admission_receipt().logical_committed_bytes;
    let logical_heap_capacity = backend.runtime_budget().logical_neural_heap_budget_bytes;
    let pressures = rows
        .iter()
        .map(|(handle, final_frame)| {
            let activity = backend.snapshot_activity_state(*handle).unwrap();
            let checkpoint = backend.snapshot_brain(*handle, snapshot_tick).unwrap().into_parts();
            assert_eq!(
                checkpoint.logical_dispatch_generation, expected_resident_dispatch,
                "pressure fixture must use the resident logical dispatch identity"
            );
            let prior = activity.pressure;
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
                    source_dispatch_generation: prior.map_or(0, |pressure| pressure.dispatch_generation),
                    source_frame_digest: prior.map_or([0; 4], |pressure| pressure.frame_digest),
                    completed_gpu_time_ns: 0,
                    queue_depth: 0,
                    logical_heap_used,
                    logical_heap_capacity,
                    brain_atp_remaining_q16: activity.brain_atp_q16,
                    brain_atp_capacity_q16: alife_core::BRAIN_ATP_Q16_MAX,
                },
            )
            .unwrap()
        })
        .collect();
    backend.install_recorded_pressure_replay(pressures).unwrap();
}
