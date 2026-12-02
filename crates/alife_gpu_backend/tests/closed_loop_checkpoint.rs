//! Real-hardware exact checkpoint/restore acceptance for the GPU-authoritative brain.
#![cfg(feature = "gpu-tests")]

mod support;

use alife_core::{
    AlphaMask, BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainGenome, Confidence,
    ConsolidationIntent, DecisionSnapshot, DevelopmentState, ExperiencePatch, ExperienceSequenceId,
    JointMotorCondition, JointPhysicalOutcome, MeasuredPhysiologyTransition, NeuralActionSelection,
    NormalizedScalar, OutcomeCreditPacket, PhenotypeCompiler, PhysicalActionOutcome,
    PhysicalContactKind, PlasticityGenomeParameters, PostActionOutcome, PreActionSnapshot,
    PredictionTargetReceipt, SemanticStateVector, SensorProfile, SignedValence, Tick, Vec3f,
};
use alife_gpu_backend::{
    GpuBrainRestoreRequest, GpuClosedLoopBackend, GpuExactPopulationCapturePollV1,
};

fn sealed_reward(
    handle: alife_gpu_backend::GpuBrainHandle,
    brain: &alife_core::BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    frame: &alife_core::PerceptionFrame,
    tick: &alife_gpu_backend::GpuClosedLoopTick,
    sequence_raw: u64,
    body_event: BodyEventDelta,
) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
    let sequence_id = ExperienceSequenceId(sequence_raw);
    assert_eq!(handle.organism_id(), frame.organism_id());
    assert_eq!(handle.class_id(), brain.brain_class_id());
    assert_eq!(handle.phenotype_hash(), brain.phenotype_hash());

    let capacity = BrainCapacityClass::n512();
    assert_eq!(capacity.id(), handle.class_id());
    let parameters =
        PlasticityGenomeParameters::try_new_v1(0.95, 1.0, 0.0, 0.25, 1.0, -2.0, 2.0, 0.5, 4.0, 0.5)
            .unwrap();
    let mut genome = BrainGenome::scaffold(42, handle.class_id())
        .with_plasticity_parameters(parameters)
        .unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let compiled =
        PhenotypeCompiler::compile(&genome, &capacity, &development, brain.sensor_profile())
            .unwrap();
    assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());

    let selection = NeuralActionSelection {
        candidate_index: tick.selection.candidate_index,
        logit: tick.selection.logit,
        confidence: tick.selection.confidence,
        active_tiles: tick.selection.active_tiles,
        active_synapses: tick.selection.active_synapses,
    };
    let command = frame.candidates()[usize::from(selection.candidate_index)]
        .to_command(
            handle.organism_id(),
            Confidence::new(selection.confidence.raw()).unwrap(),
        )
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
        &brain
            .candidate_decoder()
            .factorized_motor_channels(brain)
            .unwrap(),
        &command,
        selection.candidate_index,
        tick.speech_payload.as_ref(),
        prompted,
    )
    .unwrap();
    tick.pending_eligibility
        .identity()
        .joint_selection()
        .unwrap()
        .validate_bundle(&bundle)
        .unwrap();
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
    let after = before
        .advance(outcome_tick, body_event, physiology)
        .unwrap();
    let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
    assert_ne!(
        measured.homeostatic_delta,
        alife_core::HomeostaticDelta::zero()
    );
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
    .with_v11_joint(
        JointPhysicalOutcome::new(physical, Vec::new()).unwrap(),
        work,
    )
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
        alife_core::CognitiveContextFrame::empty(handle.organism_id(), sequence_id, frame.tick())
            .unwrap(),
    )
    .unwrap();
    let credit = OutcomeCreditPacket::from_sealed_patch(&patch)
        .unwrap()
        .with_biochemical_receptors(&receptors)
        .unwrap();
    assert!(credit.modulator().homeostatic_improvement() > 0.0);
    (patch, receptors)
}

fn install_full_recorded_pressure(
    backend: &mut GpuClosedLoopBackend,
    handle: alife_gpu_backend::GpuBrainHandle,
    final_frame: &alife_core::PerceptionFrame,
    snapshot_tick: Tick,
    prior: Option<&alife_gpu_backend::GpuClosedLoopTick>,
) {
    let activity = backend.snapshot_activity_state(handle).unwrap();
    let checkpoint = backend
        .snapshot_brain(handle, snapshot_tick)
        .unwrap()
        .into_parts();
    let pressure = alife_core::GpuPressureSample::try_new(
        backend.activity_policy(),
        alife_core::GpuPressureSampleInput {
            identity: alife_core::BrainDispatchIdentity {
                organism_id_raw: handle.organism_id().raw(),
                tick: final_frame.tick().raw(),
                class_id_raw: handle.class_id().raw(),
                handle_slot: handle.slot(),
                handle_generation: handle.generation(),
                sequence_cursor: activity.next_sequence_cursor,
                dispatch_generation: checkpoint.logical_dispatch_generation + 1,
                frame_digest: final_frame.frame_digest().0,
            },
            source_dispatch_generation: prior.map_or(0, |tick| tick.dispatch_generation),
            source_frame_digest: prior.map_or([0; 4], |tick| tick.frame_digest.0),
            completed_gpu_time_ns: 0,
            queue_depth: 0,
            logical_heap_used: backend.admission_receipt().logical_committed_bytes,
            logical_heap_capacity: backend.runtime_budget().logical_neural_heap_budget_bytes,
            brain_atp_remaining_q16: activity.brain_atp_q16,
            brain_atp_capacity_q16: alife_core::BRAIN_ATP_Q16_MAX,
        },
    )
    .unwrap();
    backend
        .install_recorded_pressure_replay(vec![pressure])
        .unwrap();
}

#[test]
fn pending_checkpoint_roundtrip_rebinds_private_receipt_and_resolves_exactly_once() {
    let organism = alife_core::OrganismId(71_001);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let mut source =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let physiology = support::test_physiology(71_001, &phenotype).unwrap();
    let source_handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &frame)
        .unwrap();
    let snapshot = source
        .snapshot_brain(source_handle, Tick::new(4_000))
        .unwrap();
    let checkpoint_digest = snapshot.canonical_digest();
    let compact = source.compact_checkpoint_authority(source_handle).unwrap();
    let mut capture_ticket = source
        .submit_exact_population_capture(Tick::new(4_000), 1, &[source_handle])
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let capture = loop {
        match source
            .poll_exact_population_capture(&mut capture_ticket)
            .unwrap()
        {
            GpuExactPopulationCapturePollV1::Ready(capture) => break capture,
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            _ => panic!("pending checkpoint capture failed or exceeded its poll deadline"),
        }
    };
    assert_eq!(
        capture.rows()[0].compact_checkpoint_authority().unwrap(),
        compact
    );

    let mut restored =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let receipt = restored
        .restore_brain(
            organism,
            phenotype.clone(),
            GpuBrainRestoreRequest::try_new(snapshot).unwrap(),
        )
        .unwrap();
    assert_eq!(receipt.checkpoint_digest, checkpoint_digest);
    let restored_snapshot = restored
        .snapshot_brain(receipt.handle, Tick::new(4_000))
        .unwrap();
    assert_eq!(restored_snapshot.canonical_digest(), checkpoint_digest);

    let pending = receipt
        .pending_eligibility
        .expect("pending checkpoint must mint a new-process receipt");
    let identity = *pending.identity();
    restored
        .discard_pending_eligibility(receipt.handle, &identity)
        .unwrap();
    assert!(restored
        .discard_pending_eligibility(receipt.handle, &identity)
        .is_err());

    let next_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4_001,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (_, next_tick) = support::tick_with_receptors(
        &mut restored,
        receipt.handle,
        &phenotype,
        &physiology,
        &next_frame,
    )
    .unwrap();
    assert_eq!(next_tick.handle, receipt.handle);
}

#[test]
fn learned_checkpoint_roundtrip_preserves_logits_and_replay_guard() {
    let organism = alife_core::OrganismId(71_002);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let mut source =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let physiology = support::test_physiology(71_002, &phenotype).unwrap();
    let source_handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    let learning_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        5_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (learning_frame, learning_tick) = support::tick_with_receptors(
        &mut source,
        source_handle,
        &phenotype,
        &physiology,
        &learning_frame,
    )
    .unwrap();
    let (learning_patch, learning_receptors) = sealed_reward(
        source_handle,
        &phenotype,
        &physiology,
        &learning_frame,
        &learning_tick,
        1,
        BodyEventDelta {
            nutrition: 1.0,
            ..BodyEventDelta::zero()
        },
    );
    source
        .apply_sealed_outcome(source_handle, &learning_patch, &learning_receptors)
        .unwrap();

    let snapshot = source
        .snapshot_brain(source_handle, Tick::new(5_001))
        .unwrap();
    let digest = snapshot.canonical_digest();
    let mut restored =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let restore = restored
        .restore_brain(
            organism,
            phenotype.clone(),
            GpuBrainRestoreRequest::try_new(snapshot).unwrap(),
        )
        .unwrap();
    assert_eq!(restore.checkpoint_digest, digest);
    assert!(restore.pending_eligibility.is_none());

    let probe = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        5_002,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (final_probe, _) = support::empty_recall(&probe);
    install_full_recorded_pressure(
        &mut source,
        source_handle,
        &final_probe,
        Tick::new(5_001),
        Some(&learning_tick),
    );
    install_full_recorded_pressure(
        &mut restored,
        restore.handle,
        &final_probe,
        Tick::new(5_001),
        None,
    );
    let (source_probe, source_tick) =
        support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &probe)
            .unwrap();
    let (probe, restored_tick) = support::tick_with_receptors(
        &mut restored,
        restore.handle,
        &phenotype,
        &physiology,
        &probe,
    )
    .unwrap();
    assert_eq!(source_probe.frame_digest(), final_probe.frame_digest());
    assert_eq!(probe.frame_digest(), final_probe.frame_digest());
    assert_eq!(
        source_tick.throttle.level,
        alife_core::NeuralThrottleLevel::Full
    );
    assert_eq!(restored_tick.throttle.level, source_tick.throttle.level);
    assert_eq!(
        restored_tick.throttle.microsteps,
        source_tick.throttle.microsteps
    );
    assert_eq!(
        restored_tick.throttle.enabled_route_ids,
        source_tick.throttle.enabled_route_ids
    );
    for tick in [&source_tick, &restored_tick] {
        assert_eq!(tick.pressure.completed_gpu_time_ns, 0);
        assert_eq!(tick.pressure.queue_depth, 0);
    }
    assert_eq!(
        source_tick.selection.candidate_index,
        restored_tick.selection.candidate_index
    );
    assert_eq!(
        source_tick.selection.logit.to_bits(),
        restored_tick.selection.logit.to_bits()
    );

    let (duplicate, duplicate_receptors) = sealed_reward(
        restore.handle,
        &phenotype,
        &physiology,
        &probe,
        &restored_tick,
        1,
        BodyEventDelta {
            nutrition: 1.0,
            ..BodyEventDelta::zero()
        },
    );
    assert!(restored
        .apply_sealed_outcome(restore.handle, &duplicate, &duplicate_receptors)
        .is_err());
}

#[test]
fn resolved_locomotion_block_recall_survives_reopening_with_the_gpu_checkpoint() {
    use alife_core::{
        ActionId, ActionKind, ActionTarget, CandidateActionFamily, ExecutedChannelEvidenceV1,
        FinalizedMemoryRecall, MemoryBank, MemoryBankConfig, MotorChannel, OrganismId,
        PerceptionFrame, PerceptionFrameDraft, WorldEntityId,
    };
    use alife_gpu_backend::{GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput};

    let organism = OrganismId(71_006);
    let profile = SensorProfile::GroundedObjectSlotsV1;
    let capacity = BrainCapacityClass::n512();
    let parameters =
        PlasticityGenomeParameters::try_new_v1(0.95, 1.0, 0.0, 0.25, 1.0, -2.0, 2.0, 0.5, 4.0, 0.5)
            .unwrap();
    let mut genome = BrainGenome::scaffold(42, capacity.id())
        .with_plasticity_parameters(parameters)
        .unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype = PhenotypeCompiler::compile(&genome, &capacity, &development, profile).unwrap();
    let physiology = support::test_physiology(71_006, &phenotype).unwrap();
    let draft = |tick, count| {
        let base = support::perception_frame_for_profile_at_tick(
            organism.raw(),
            tick,
            profile,
            true,
            count,
        );
        let mut candidates = base.candidates().to_vec();
        for (index, candidate) in candidates.iter_mut().enumerate() {
            candidate.kind = ActionKind::Move;
            candidate.family = CandidateActionFamily::Approach;
            candidate.action_id = ActionId(101);
            candidate.target = ActionTarget::new(
                Some(WorldEntityId(11 + index as u64)),
                Some(Vec3f::new((index + 1) as f32, 0.0, 0.0)),
            );
        }
        PerceptionFrameDraft::new(
            organism,
            base.tick(),
            profile,
            base.sensory().clone(),
            base.body(),
            *base.homeostasis(),
            candidates,
            base.profile_provenance(),
            base.grounded_object_slots().to_vec(),
        )
        .unwrap()
    };
    let finalize = |bank: &MemoryBank, draft: PerceptionFrameDraft| {
        let mut recall = bank.recall_frame(&draft).unwrap();
        bank.populate_blockage_support(&mut recall).unwrap();
        recall.finalize(draft).unwrap()
    };
    let tick_gpu = |backend: &mut GpuClosedLoopBackend,
                    handle,
                    frame: &PerceptionFrame,
                    recall: &FinalizedMemoryRecall| {
        let upload = backend
            .prepare_memory_context_upload(handle, frame, recall)
            .unwrap();
        let upload =
            support::bind_chemistry_receptor_effects(upload, &phenotype, &physiology, frame.tick())
                .unwrap();
        let input = GpuClosedLoopMemoryTickInput::try_new(handle, frame, &upload).unwrap();
        let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
        backend.tick_memory_batch(&batch).unwrap().remove(0)
    };

    let mut source =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    let mut bank =
        MemoryBank::new(MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::ZERO).unwrap()).unwrap();
    let mut last = None;
    for sequence in 1..=3 {
        let (frame, recall) = finalize(&bank, draft(5000 + 2 * sequence, 1));
        let tick = tick_gpu(&mut source, handle, &frame, &recall);
        let (basis, receptors) = sealed_reward(
            handle,
            &phenotype,
            &physiology,
            &frame,
            &tick,
            sequence,
            BodyEventDelta {
                nutrition: 1.0,
                ..BodyEventDelta::zero()
            },
        );
        let bundle = basis.selected_bundle().unwrap().clone();
        let command = &bundle.channels[0];
        assert_eq!(command.channel, MotorChannel::Locomotion);
        let physical = PhysicalActionOutcome {
            contact: PhysicalContactKind::Blocked,
            target_entity: Some(WorldEntityId(7)),
            displacement: Vec3f::ZERO,
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.01).unwrap(),
        };
        let body = BodyEventDelta {
            perceived_novelty: 0.1,
            ..BodyEventDelta::zero()
        };
        let channel =
            alife_core::experience::ChannelPhysicalOutcome::new(command.channel, physical)
                .unwrap()
                .with_execution_evidence(
                    ExecutedChannelEvidenceV1::new(
                        command.primitive,
                        command.target.and_then(|target| target.entity),
                        false,
                        body,
                    )
                    .unwrap(),
                )
                .unwrap();
        let joint = JointPhysicalOutcome::new(physical, Vec::new())
            .unwrap()
            .with_channel_outcomes(vec![channel])
            .unwrap();
        let before = BiochemistryState::new(&physiology, frame.tick()).unwrap();
        let after = before
            .advance(Tick(frame.tick().raw() + 1), body, &physiology)
            .unwrap();
        let work = alife_core::CognitiveWorkReceipt::zero();
        let mut outcome = basis.outcome().clone();
        outcome.success = false;
        outcome.frustration_delta = NormalizedScalar::new(0.1).unwrap();
        let outcome = outcome
            .with_measured_physiology(MeasuredPhysiologyTransition::new(before, after).unwrap())
            .unwrap()
            .with_v12_joint(joint, work)
            .unwrap();
        let decision = basis
            .decision()
            .clone()
            .with_finalized_memory_recall(&frame, &recall, 0)
            .unwrap();
        let patch = ExperiencePatch::new_v12_with_decision(
            basis.pre_action().clone(),
            decision,
            bundle,
            outcome,
            basis.prediction_target().unwrap().clone(),
            work,
            alife_core::CognitiveContextFrame::empty(
                organism,
                ExperienceSequenceId(sequence),
                frame.tick(),
            )
            .unwrap(),
        )
        .unwrap();
        let update = source
            .apply_sealed_outcome(handle, &patch, &receptors)
            .unwrap();
        eprintln!(
            "blocked route fast-weight changes: {}",
            update.fast_weights_changed
        );
        assert!(source
            .apply_sealed_outcome(handle, &patch, &receptors)
            .is_err());
        bank.observe_sealed_patch(&patch).unwrap();
        last = Some(tick);
    }

    let saved = source.snapshot_brain(handle, Tick(5007)).unwrap();
    let checksum = saved.canonical_digest();
    let mem_bytes = serde_json::to_vec(&bank).unwrap();
    let cold_bank: MemoryBank = serde_json::from_slice(&mem_bytes).unwrap();
    let mut reopened =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let restore = reopened
        .restore_brain(
            organism,
            phenotype.clone(),
            GpuBrainRestoreRequest::try_new(saved).unwrap(),
        )
        .unwrap();
    assert_eq!(restore.checkpoint_digest, checksum);
    assert!(restore.pending_eligibility.is_none());

    let (before, evidence) = finalize(&bank, draft(5008, 2));
    let (after, cold_evidence) = finalize(&cold_bank, draft(5008, 2));
    assert_eq!(before, after);
    assert_eq!(
        evidence.blockage_support(),
        cold_evidence.blockage_support()
    );
    let support = evidence.blockage_support().unwrap();
    assert!(support[0] > 0.5, "{support:?}");
    assert_eq!(support[1], 0.0);
    assert_eq!(serde_json::to_vec(&cold_bank).unwrap(), mem_bytes);
    install_full_recorded_pressure(&mut source, handle, &before, Tick(5007), last.as_ref());
    install_full_recorded_pressure(&mut reopened, restore.handle, &after, Tick(5007), None);
    let control = tick_gpu(&mut source, handle, &before, &evidence);
    let restored = tick_gpu(&mut reopened, restore.handle, &after, &cold_evidence);
    assert_eq!(control.selection, restored.selection);
    assert_eq!(
        control.factorized_motor_candidates,
        restored.factorized_motor_candidates
    );
    let a = source
        .candidate_logits_for_evidence(handle, &before, control.pending_eligibility.identity())
        .unwrap();
    let b = reopened
        .candidate_logits_for_evidence(
            restore.handle,
            &after,
            restored.pending_eligibility.identity(),
        )
        .unwrap();
    assert_eq!(
        a.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn completed_sleep_staging_restores_and_commits_one_physical_swap() {
    let organism = alife_core::OrganismId(71_003);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let mut source =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let physiology = support::test_physiology(71_003, &phenotype).unwrap();
    let handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    let frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        6_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (frame, tick) =
        support::tick_with_receptors(&mut source, handle, &phenotype, &physiology, &frame).unwrap();
    let (patch, receptors) = sealed_reward(
        handle,
        &phenotype,
        &physiology,
        &frame,
        &tick,
        1,
        BodyEventDelta {
            nutrition: 1.0,
            ..BodyEventDelta::zero()
        },
    );
    source
        .apply_sealed_outcome(handle, &patch, &receptors)
        .unwrap();
    let replay = source.build_sleep_replay_batch(handle).unwrap();
    let request = source
        .prepare_sleep_consolidation(handle, ConsolidationIntent { cycle_id: 1 }, &replay)
        .unwrap();
    let job = source
        .submit_sleep_consolidation(handle, &request, &replay)
        .unwrap();
    let staged = source
        .poll_sleep_consolidation(handle, job)
        .unwrap()
        .unwrap();
    let completed_parts = source
        .snapshot_completed_sleep_staging(handle, &request, &staged.staged)
        .unwrap();
    let snapshot = source.snapshot_brain(handle, Tick::new(6_001)).unwrap();

    let mut restored =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let restore = restored
        .restore_brain(
            organism,
            phenotype.clone(),
            GpuBrainRestoreRequest::try_new(snapshot).unwrap(),
        )
        .unwrap();
    let restored_staging = restored
        .restore_completed_sleep_staging(
            restore.handle,
            &request,
            &replay,
            &staged.staged,
            completed_parts,
        )
        .unwrap();
    assert_eq!(restored_staging.staged, staged.staged);

    let first = restored
        .commit_sleep_consolidation(restore.handle, &request, &restored_staging.staged)
        .unwrap();
    let second = restored
        .commit_sleep_consolidation(restore.handle, &request, &restored_staging.staged)
        .unwrap();
    assert_eq!(first.commit_digest, second.commit_digest);
    assert_eq!(first.output_generation, request.expected_output_generation);
    assert_eq!(first.generation_swaps, 1);
}

#[test]
fn empty_population_checkpoint_preserves_identity_without_gpu_copies() {
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let handle = backend
        .insert_brain(
            alife_core::OrganismId(5_107),
            support::controlled_learning_n512_phenotype(1.0),
        )
        .unwrap();
    // Empty requests cannot silently omit an existing resident.
    assert!(backend
        .submit_exact_population_capture(Tick::new(100), 1, &[])
        .is_err());
    backend.remove_brain(handle).unwrap();
    let mut ticket = backend
        .submit_exact_population_capture(Tick::new(100), 1, &[])
        .unwrap();
    assert_eq!(ticket.gpu_copy_submissions(), 0);
    assert_eq!(ticket.map_operations(), 0);
    assert_eq!(ticket.staging_bytes(), 0);
    let GpuExactPopulationCapturePollV1::Ready(capture) =
        backend.poll_exact_population_capture(&mut ticket).unwrap()
    else {
        panic!("empty capture must complete immediately");
    };
    assert_eq!(capture.checkpoint_tick(), Tick::new(100));
    assert_eq!(capture.capture_transaction_generation(), 1);
    assert!(capture.rows().is_empty());
    assert_eq!(
        backend
            .exact_population_capture_metrics()
            .gpu_copy_submissions,
        0
    );
    assert_eq!(backend.exact_population_capture_metrics().map_operations, 0);
    assert!(backend.poll_exact_population_capture(&mut ticket).is_err());
    assert!(backend
        .submit_exact_population_capture(Tick::new(101), 1, &[])
        .is_err());
    assert!(backend
        .submit_exact_population_capture(Tick::new(101), 2, &[])
        .is_ok());
}

#[test]
fn exact_population_capture_is_one_nonblocking_identity_bound_gpu_transaction() {
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let organisms = [alife_core::OrganismId(5_105), alife_core::OrganismId(5_106)];
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    println!(
        "PHASE31_GPU_ADAPTER={} BACKEND={:?}",
        backend.hardware_receipt().adapter_name,
        backend.hardware_receipt().backend_api
    );
    let handles =
        organisms.map(|organism| backend.insert_brain(organism, phenotype.clone()).unwrap());
    let submissions_before_rejection = backend
        .exact_population_capture_metrics()
        .gpu_copy_submissions;
    let mut foreign_backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let foreign = foreign_backend
        .insert_brain(alife_core::OrganismId(71_103), phenotype.clone())
        .unwrap();
    assert!(backend
        .submit_exact_population_capture(Tick::new(100), 1, &[foreign])
        .is_err());
    let stale = backend
        .insert_brain(alife_core::OrganismId(71_104), phenotype)
        .unwrap();
    backend.remove_brain(stale).unwrap();
    assert!(backend
        .submit_exact_population_capture(Tick::new(100), 1, &[stale])
        .is_err());
    assert!(backend
        .submit_exact_population_capture(Tick::new(100), 1, &handles[..1])
        .is_err());
    assert_eq!(
        backend
            .exact_population_capture_metrics()
            .gpu_copy_submissions,
        submissions_before_rejection,
        "foreign and stale identity must fail before GPU submission"
    );

    let mut tick_t = backend
        .submit_exact_population_capture(Tick::new(100), 1, &handles)
        .unwrap();
    assert_eq!(tick_t.capture_transaction_generation(), 1);
    assert_ne!(tick_t.population_set_digest(), [0; 4]);
    assert_eq!(tick_t.gpu_copy_submissions(), 1);
    assert_eq!(tick_t.map_operations(), 1);
    assert!(tick_t.staging_bytes() > 0);

    // The later topology upload is queued after the capture copy. It may
    // advance the live resident before mapping completes, but cannot change
    // the already ordered tick-T bytes.
    backend
        .set_v11_dendritic_branches(handles[0], alife_core::DendriticBranchSet::default())
        .unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let captured_t = loop {
        match backend.poll_exact_population_capture(&mut tick_t).unwrap() {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuExactPopulationCapturePollV1::Pending => {
                panic!("tick-T exact population capture exceeded the bounded poll deadline")
            }
            GpuExactPopulationCapturePollV1::Ready(capture) => break capture,
            GpuExactPopulationCapturePollV1::Failed(failure) => {
                panic!("tick-T exact population capture failed: {failure:?}")
            }
        }
    };
    assert_eq!(captured_t.checkpoint_tick(), Tick::new(100));
    assert_eq!(captured_t.capture_transaction_generation(), 1);
    assert_eq!(
        captured_t.population_set_digest(),
        tick_t.population_set_digest()
    );
    assert_eq!(captured_t.rows().len(), handles.len());
    for (row, handle) in captured_t.rows().iter().zip(handles) {
        assert_eq!(row.identity().organism_id, handle.organism_id());
        assert_eq!(row.identity().class_id, handle.class_id());
        assert_eq!(row.identity().slot, handle.slot());
        assert_eq!(row.identity().slot_generation, handle.generation());
        assert_eq!(row.identity().phenotype_hash, handle.phenotype_hash());
        assert!(row.identity().graph_epoch > 0);
        assert!(row.identity().logical_dispatch_generation > 0);
        assert!(row.identity().active_activation_side <= 1);
        assert!(row.identity().active_weight_generation > 0);
        assert!(row.identity().active_weight_bank <= 1);
        assert!(row.identity().active_eligibility_generation > 0);
        assert!(row.identity().active_eligibility_bank <= 1);
        assert!(row.identity().replay_journal_generation > 0);
        assert!(row.identity().transaction_generation > 0);
        assert_eq!(row.identity().activity_sequence_cursor, 1);
        assert!(row.identity().last_throttle.is_none());
        assert!(row.identity().last_work.is_none());
        assert!(!row.immutable_plan_bytes().is_empty());
        assert!(!row.immutable_weight_bytes().is_empty());
        assert!(!row.mutable_state_bytes().is_empty());
    }

    let mut after_advance = backend
        .submit_exact_population_capture(Tick::new(101), 2, &handles)
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let captured_after = loop {
        match backend
            .poll_exact_population_capture(&mut after_advance)
            .unwrap()
        {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuExactPopulationCapturePollV1::Pending => {
                panic!("post-advance exact population capture exceeded the bounded poll deadline")
            }
            GpuExactPopulationCapturePollV1::Ready(capture) => break capture,
            GpuExactPopulationCapturePollV1::Failed(failure) => {
                panic!("post-advance exact population capture failed: {failure:?}")
            }
        }
    };
    assert_ne!(
        captured_t.rows()[0].immutable_plan_bytes(),
        captured_after.rows()[0].immutable_plan_bytes(),
        "the first capture must retain immutable tick-T bytes after live advance"
    );
    assert_ne!(
        captured_t.rows()[0].identity().v11,
        captured_after.rows()[0].identity().v11,
        "the capture identity must bind the graph state paired with the copied plan"
    );
    assert_eq!(captured_t.rows()[1], captured_after.rows()[1]);
    assert_eq!(tick_t.retained_staging_bytes(), 0);
    assert_eq!(after_advance.retained_staging_bytes(), 0);

    let released_before_failure = backend
        .exact_population_capture_metrics()
        .released_staging_bytes;
    let mut forced_failure = backend
        .submit_exact_population_capture(Tick::new(101), 3, &handles)
        .unwrap();
    let forced_bytes = forced_failure.staging_bytes();
    forced_failure.force_decode_identity_failure_for_test();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let failure = loop {
        match backend
            .poll_exact_population_capture(&mut forced_failure)
            .unwrap()
        {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuExactPopulationCapturePollV1::Pending => {
                panic!("forced-failure capture exceeded the bounded poll deadline")
            }
            GpuExactPopulationCapturePollV1::Ready(_) => {
                panic!("forced identity mismatch unexpectedly completed")
            }
            GpuExactPopulationCapturePollV1::Failed(failure) => break failure,
        }
    };
    assert_eq!(
        failure.stage,
        alife_gpu_backend::GpuExactPopulationCaptureFailureStageV1::DecodeIdentity
    );
    assert_eq!(forced_failure.retained_staging_bytes(), 0);
    assert_eq!(
        backend
            .exact_population_capture_metrics()
            .released_staging_bytes,
        released_before_failure + forced_bytes
    );
    assert!(matches!(
        backend
            .poll_exact_population_capture(&mut forced_failure)
            .unwrap(),
        GpuExactPopulationCapturePollV1::Failed(repeated) if repeated == failure
    ));
    assert_eq!(
        backend
            .exact_population_capture_metrics()
            .released_staging_bytes,
        released_before_failure + forced_bytes,
        "terminal failure polling must not release or account staging twice"
    );
}

#[test]
fn joint_pending_checkpoint_preserves_exact_confidence_and_legacy_pending_banks() {
    let organism = alife_core::OrganismId(71_019);
    let capacity = BrainCapacityClass::n512();
    let genome = support::two_head_n512_genome();
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap();
    let template = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4100,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let mut candidates = template.candidates().to_vec();
    for (index, candidate) in candidates.iter_mut().enumerate() {
        candidate.kind = if index == 0 {
            alife_core::ActionKind::Move
        } else {
            alife_core::ActionKind::Interact
        };
        candidate.family = if index == 0 {
            alife_core::CandidateActionFamily::Approach
        } else {
            alife_core::CandidateActionFamily::Ingest
        };
        candidate.action_id = alife_core::ActionId(if index == 0 { 102 } else { 210 });
        candidate.sensor_confidence = Confidence::new(0.731234).unwrap();
        candidate.target =
            alife_core::ActionTarget::new(None, Some(Vec3f::new(index as f32 + 2.0, 0.0, 1.0)));
    }
    let frame = alife_core::PerceptionFrame::new(
        organism,
        template.tick(),
        template.sensor_profile(),
        template.sensory().clone(),
        template.body(),
        *template.homeostasis(),
        candidates,
        template.profile_provenance(),
        template.grounded_object_slots().to_vec(),
    )
    .unwrap();
    let mut source =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let physiology = support::test_physiology(71_019, &phenotype).unwrap();
    let handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    let (frame, tick) =
        support::tick_with_receptors(&mut source, handle, &phenotype, &physiology, &frame).unwrap();
    let proof = tick
        .pending_eligibility
        .identity()
        .joint_selection()
        .unwrap();
    assert_eq!(
        proof.candidate_slots().iter().filter(|v| **v != 0).count(),
        2
    );
    assert_eq!(
        tick.selection.confidence.raw().to_bits(),
        0.731234_f32.to_bits()
    );
    let command = frame.candidates()[tick.selection.candidate_index as usize]
        .to_command(organism, tick.selection.confidence)
        .unwrap();
    let bundle = alife_core::factorized_motor_bundle_for_candidates(
        organism,
        ExperienceSequenceId(1),
        frame.tick(),
        &frame,
        tick.factorized_motor_candidates,
        &phenotype
            .candidate_decoder()
            .factorized_motor_channels(&phenotype)
            .unwrap(),
        &command,
        tick.selection.candidate_index,
        tick.speech_payload.as_ref(),
        false,
    )
    .unwrap();
    proof.validate_bundle(&bundle).unwrap();
    let snapshot = source.snapshot_brain(handle, frame.tick()).unwrap();
    let mut restored =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let restored_receipt = restored
        .restore_brain(
            organism,
            phenotype.clone(),
            GpuBrainRestoreRequest::try_new(snapshot.clone()).unwrap(),
        )
        .unwrap();
    let restored_pending = restored_receipt.pending_eligibility.unwrap();
    assert_eq!(restored_pending.identity().joint_selection(), Some(proof));
    assert_eq!(
        restored
            .snapshot_brain(restored_receipt.handle, frame.tick())
            .unwrap()
            .canonical_digest(),
        snapshot.canonical_digest()
    );
    restored
        .discard_pending_eligibility(restored_receipt.handle, restored_pending.identity())
        .unwrap();
    restored.remove_brain(restored_receipt.handle).unwrap();
    source
        .discard_pending_eligibility(handle, tick.pending_eligibility.identity())
        .unwrap();

    // A single Inspect candidate has the identical eligibility interpretation
    // under the historical global-only path. Remove only the optional metadata,
    // then prove a live legacy pending restore keeps every acquired bank bit.
    let legacy_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4101,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        1,
    );
    let (legacy_frame, _) =
        support::tick_with_receptors(&mut source, handle, &phenotype, &physiology, &legacy_frame)
            .unwrap();
    let mut parts = source
        .snapshot_brain(handle, legacy_frame.tick())
        .unwrap()
        .into_parts();
    let pending = parts.pending_eligibility.unwrap();
    parts.pending_eligibility = Some(pending.with_joint_selection(None).unwrap());
    let legacy =
        alife_gpu_backend::GpuBrainCheckpointSnapshot::try_from_parts(parts.clone()).unwrap();
    let legacy_receipt = restored
        .restore_brain(
            organism,
            phenotype.clone(),
            GpuBrainRestoreRequest::try_new(legacy.clone()).unwrap(),
        )
        .unwrap();
    let pending = legacy_receipt.pending_eligibility.unwrap();
    assert_eq!(pending.identity().joint_selection(), None);
    let after = restored
        .snapshot_brain(legacy_receipt.handle, legacy_frame.tick())
        .unwrap();
    assert_eq!(after.canonical_digest(), legacy.canonical_digest());
    assert_eq!(after.into_parts(), parts);
    restored
        .discard_pending_eligibility(legacy_receipt.handle, pending.identity())
        .unwrap();
    let new_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4102,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        1,
    );
    let (_, new_tick) = support::tick_with_receptors(
        &mut restored,
        legacy_receipt.handle,
        &phenotype,
        &physiology,
        &new_frame,
    )
    .unwrap();
    assert!(new_tick
        .pending_eligibility
        .identity()
        .joint_selection()
        .is_some());
    restored
        .discard_pending_eligibility(
            legacy_receipt.handle,
            new_tick.pending_eligibility.identity(),
        )
        .unwrap();
}
