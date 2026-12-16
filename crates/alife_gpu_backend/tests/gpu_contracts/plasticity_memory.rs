mod eligibility {
    #![cfg(feature = "gpu-tests")]

    use alife_core::{OrganismId, ScaffoldContractError, SensorProfile};
    use alife_gpu_backend::{GpuClosedLoopBackend, GPU_CLOSED_LOOP_TICK_READBACK_BYTES};

    use crate::support;

    #[test]
    fn pending_transaction_blocks_the_next_frame_until_gpu_discard() {
        let mut backend = GpuClosedLoopBackend::new_required(support::scaling::bounded_profile(
            128 * 1024 * 1024,
            128 * 1024 * 1024,
            2,
            2,
        ))
        .expect("required Vulkan backend");
        let phenotype = support::n512_phenotype(71);
        let physiology = support::test_physiology(71, &phenotype).unwrap();
        let handle = backend.insert_brain(OrganismId(1), phenotype.clone()).unwrap();
        let first_frame =
            support::perception_frame_for_profile_at_tick(1, 1, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let first =
            support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &first_frame).unwrap().1;
        assert_eq!(first.compact_readback_bytes, GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
        assert_eq!(backend.pending_eligibility(handle).unwrap(), Some(first.pending_eligibility));
        let blocked_frame =
            support::perception_frame_for_profile_at_tick(1, 2, SensorProfile::PrivilegedAffordanceV1, false, 2);
        assert_eq!(
            support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &blocked_frame,).unwrap_err(),
            ScaffoldContractError::LearningReplayRejected
        );

        let discard = backend.discard_pending_eligibility(handle, first.pending_eligibility.identity()).unwrap();
        assert_eq!(
            discard.discarded_staging_generation,
            first.pending_eligibility.identity().staging_eligibility_generation()
        );
        assert_eq!(backend.pending_eligibility(handle).unwrap(), None);

        let second_frame = support::perception_frame_for_profile_at_tick(
            1,
            3,
            alife_core::SensorProfile::PrivilegedAffordanceV1,
            false,
            2,
        );
        let second =
            support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &second_frame).unwrap().1;
        assert_eq!(
            second.pending_eligibility.identity().active_eligibility_generation(),
            first.pending_eligibility.identity().active_eligibility_generation()
        );
        backend.discard_pending_eligibility(handle, second.pending_eligibility.identity()).unwrap();
    }
}

mod fast_plasticity {
    //! Real-hardware tests for sealed-outcome GPU fast plasticity.
    //!
    //! These tests apply sealed experience patches through the production GPU path.
    #![cfg(feature = "gpu-tests")]

    use crate::support;

    use alife_core::{
        AlphaMask, BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainGenome, Confidence, DecisionSnapshot,
        DevelopmentState, ExperiencePatch, ExperienceSequenceId, HomeostaticDelta, JointMotorCondition,
        JointPhysicalOutcome, MeasuredPhysiologyTransition, NeuralActionSelection, NormalizedScalar,
        OutcomeCreditPacket, PhenotypeCompiler, PhysicalActionOutcome, PhysicalContactKind, PlasticityGenomeParameters,
        PostActionOutcome, PreActionSnapshot, PredictionTargetReceipt, SemanticStateVector, SensorProfile,
        SignedValence, Tick, Vec3f,
    };
    use alife_gpu_backend::GpuClosedLoopBackend;

    const GPU_LEARNING_TOLERANCE: f32 = 1.0e-5;

    fn controlled_learning_fixture(modulator_sign: f32) -> (BrainGenome, DevelopmentState, alife_core::BrainPhenotype) {
        let capacity = BrainCapacityClass::n512();
        let parameters =
            PlasticityGenomeParameters::try_new_v1(0.95, 1.0, 0.0, 0.25, modulator_sign, -2.0, 2.0, 0.5, 4.0, 0.5)
                .unwrap();
        let mut genome = BrainGenome::scaffold(42, capacity.id()).with_plasticity_parameters(parameters).unwrap();
        genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
        let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let phenotype =
            PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::PrivilegedAffordanceV1)
                .unwrap();
        (genome, development, phenotype)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fixture validates independent resident, compiler, physiology, frame, tick, and outcome authorities"
    )]
    fn sealed_measured_event(
        handle: alife_gpu_backend::GpuBrainHandle,
        brain: &alife_core::BrainPhenotype,
        genome: &BrainGenome,
        development: &DevelopmentState,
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
        assert_eq!(genome.id, development.genome_id);
        let capacity = BrainCapacityClass::n512();
        assert_eq!(capacity.id(), handle.class_id());
        let compiled = PhenotypeCompiler::compile(genome, &capacity, development, brain.sensor_profile()).unwrap();
        assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());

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
            development.clone(),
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
        let receptors = support::physiology_receptor_frame(physiology, frame.tick()).unwrap();
        assert_eq!(receptors, before.neural_receptor_frame(physiology).unwrap());
        assert!(!receptors.activations.is_empty());
        let outcome_tick = Tick::new(frame.tick().raw() + 1);
        let after = before.advance(outcome_tick, body_event, physiology).unwrap();
        let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
        assert_ne!(measured.homeostatic_delta, HomeostaticDelta::zero());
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
        OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
        (patch, receptors)
    }

    fn nutrition_event() -> BodyEventDelta {
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() }
    }

    fn harm_event() -> BodyEventDelta {
        BodyEventDelta { damage: 0.8, energy: -0.2, ..BodyEventDelta::zero() }
    }

    use crate::install_full_recorded_pressures;

    fn matched_chemistry_tick(
        backend: &mut GpuClosedLoopBackend,
        rows: &[(
            alife_gpu_backend::GpuBrainHandle,
            &alife_core::BrainPhenotype,
            &alife_core::CreaturePhenotype,
            &alife_core::PerceptionFrame,
        )],
    ) -> Result<
        Vec<(alife_core::PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick)>,
        alife_core::ScaffoldContractError,
    > {
        if rows.is_empty() {
            return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
        }
        let final_frames = rows.iter().map(|(_, _, _, source)| support::empty_recall(source).0).collect::<Vec<_>>();
        if final_frames.iter().any(|frame| frame.tick() != final_frames[0].tick()) {
            return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
        }
        let dispatch_generation = backend.runtime_counters_for_test().0 + 1;
        let pressure_rows =
            rows.iter().zip(&final_frames).map(|((handle, _, _, _), frame)| (*handle, frame)).collect::<Vec<_>>();
        install_full_recorded_pressures(backend, &pressure_rows, final_frames[0].tick(), dispatch_generation);
        let result = support::tick_chemistry_batch(backend, rows)?;
        if result.len() != rows.len() {
            return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
        }
        for (index, (frame, tick)) in result.iter().enumerate() {
            assert_eq!(frame.frame_digest(), final_frames[index].frame_digest());
            assert_eq!(tick.pressure.dispatch_generation, dispatch_generation);
            assert_eq!(tick.pressure.frame_digest, final_frames[index].frame_digest().0);
            assert_eq!(tick.throttle.level, alife_core::NeuralThrottleLevel::Full);
            assert_eq!(tick.pressure.completed_gpu_time_ns, 0);
            assert_eq!(tick.pressure.queue_depth, 0);
            assert_eq!(tick.throttle.microsteps, result[0].1.throttle.microsteps);
            assert_eq!(tick.throttle.enabled_route_ids, result[0].1.throttle.enabled_route_ids);
        }
        Ok(result)
    }

    #[test]
    fn reward_and_pain_change_the_next_decision_in_opposite_directions() {
        let (learning_genome, learning_development, learning_phenotype) = controlled_learning_fixture(1.0);
        let (control_genome, control_development, control_phenotype) = controlled_learning_fixture(0.0);
        assert_eq!(learning_phenotype.neuron_count(), control_phenotype.neuron_count());
        assert_eq!(learning_phenotype.synapses(), control_phenotype.synapses());
        let organisms = [
            alife_core::OrganismId(4_131),
            alife_core::OrganismId(4_132),
            alife_core::OrganismId(4_133),
            alife_core::OrganismId(4_134),
        ];
        let mut backend =
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap();
        let handles = [
            backend.insert_brain(organisms[0], learning_phenotype.clone()).unwrap(),
            backend.insert_brain(organisms[1], control_phenotype.clone()).unwrap(),
            backend.insert_brain(organisms[2], learning_phenotype.clone()).unwrap(),
            backend.insert_brain(organisms[3], control_phenotype.clone()).unwrap(),
        ];
        let physiologies = [
            support::test_physiology(42, &learning_phenotype).unwrap(),
            support::test_physiology(42, &control_phenotype).unwrap(),
            support::test_physiology(42, &learning_phenotype).unwrap(),
            support::test_physiology(42, &control_phenotype).unwrap(),
        ];
        let phenotype_for = |index: usize| {
            if index.is_multiple_of(2) {
                &learning_phenotype
            } else {
                &control_phenotype
            }
        };
        let tick_at = |backend: &mut GpuClosedLoopBackend, tick_raw| {
            let frames = organisms.map(|organism| {
                let source = support::perception_frame_for_profile_at_tick(
                    organism.raw(),
                    tick_raw,
                    SensorProfile::PrivilegedAffordanceV1,
                    true,
                    2,
                );
                // Exploration draws differ by organism. With empty recall, zero novelty
                // keeps both candidates and their sensory cues while isolating plasticity.
                let mut sensory = source.sensory().clone();
                sensory.channels.novelty_signal = NormalizedScalar::ZERO;
                alife_core::PerceptionFrame::new(
                    organism,
                    source.tick(),
                    source.sensor_profile(),
                    sensory,
                    source.body(),
                    *source.homeostasis(),
                    source.candidates().to_vec(),
                    source.profile_provenance(),
                    source.grounded_object_slots().to_vec(),
                )
                .unwrap()
            });
            let rows = std::array::from_fn::<_, 4, _>(|index| {
                (handles[index], phenotype_for(index), &physiologies[index], &frames[index])
            });
            matched_chemistry_tick(backend, &rows).unwrap().into_iter().unzip::<_, _, Vec<_>, Vec<_>>()
        };
        for exposure in 0_u64..8 {
            let (_, ticks) = tick_at(&mut backend, 1_200 + exposure * 2);
            assert_eq!(ticks[0].selection.candidate_index, ticks[1].selection.candidate_index);
            assert_eq!(ticks[2].selection.candidate_index, ticks[3].selection.candidate_index);
            assert!((ticks[0].selection.logit - ticks[1].selection.logit).abs() <= f32::EPSILON);
            assert!((ticks[2].selection.logit - ticks[3].selection.logit).abs() <= f32::EPSILON);
            for tick in &ticks {
                assert_eq!(backend.pending_eligibility(tick.handle).unwrap(), Some(tick.pending_eligibility));
                backend
                    .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
                    .unwrap_or_else(|error| panic!("activation-only warmup exposure {exposure} failed: {error:?}"));
                assert!(backend
                    .read_active_fast_weights_for_test(tick.handle)
                    .unwrap()
                    .iter()
                    .all(|value| *value == 0.0));
            }
        }
        let (frames, before) = tick_at(&mut backend, 1_300);
        assert_eq!(before[0].selection.candidate_index, before[1].selection.candidate_index);
        assert_eq!(before[2].selection.candidate_index, before[3].selection.candidate_index);
        assert!((before[0].selection.logit - before[1].selection.logit).abs() <= f32::EPSILON);
        assert!((before[2].selection.logit - before[3].selection.logit).abs() <= f32::EPSILON);
        let reward = sealed_measured_event(
            handles[0],
            &learning_phenotype,
            &learning_genome,
            &learning_development,
            &physiologies[0],
            &frames[0],
            &before[0],
            9,
            nutrition_event(),
        );
        let reward_control = sealed_measured_event(
            handles[1],
            &control_phenotype,
            &control_genome,
            &control_development,
            &physiologies[1],
            &frames[1],
            &before[1],
            9,
            nutrition_event(),
        );
        let pain = sealed_measured_event(
            handles[2],
            &learning_phenotype,
            &learning_genome,
            &learning_development,
            &physiologies[2],
            &frames[2],
            &before[2],
            9,
            harm_event(),
        );
        let pain_control = sealed_measured_event(
            handles[3],
            &control_phenotype,
            &control_genome,
            &control_development,
            &physiologies[3],
            &frames[3],
            &before[3],
            9,
            harm_event(),
        );
        assert_eq!(reward.1, reward_control.1);
        assert_eq!(pain.1, pain_control.1);
        let reward_credit =
            OutcomeCreditPacket::from_sealed_patch(&reward.0).unwrap().with_biochemical_receptors(&reward.1).unwrap();
        let pain_credit =
            OutcomeCreditPacket::from_sealed_patch(&pain.0).unwrap().with_biochemical_receptors(&pain.1).unwrap();
        assert!(reward_credit.modulator().homeostatic_improvement() > 0.0);
        assert!(pain_credit.modulator().homeostatic_improvement() < 0.0);
        let receipts = backend
            .apply_sealed_outcome_batch(&[
                (handles[0], &reward.0, &reward.1),
                (handles[1], &reward_control.0, &reward_control.1),
                (handles[2], &pain.0, &pain.1),
                (handles[3], &pain_control.0, &pain_control.1),
            ])
            .unwrap();
        assert!(receipts[0].fast_weights_changed > 0);
        assert_eq!(receipts[1].fast_weights_changed, 0);
        assert!(receipts[2].fast_weights_changed > 0);
        assert_eq!(receipts[3].fast_weights_changed, 0);
        assert_eq!(receipts[1].max_abs_delta, 0.0);
        assert_eq!(receipts[3].max_abs_delta, 0.0);

        let (_, after) = tick_at(&mut backend, 1_302);
        let reward_delta = after[0].selection.logit - after[1].selection.logit;
        let pain_delta = after[2].selection.logit - after[3].selection.logit;
        assert!(reward_delta.abs() > GPU_LEARNING_TOLERANCE);
        assert!(pain_delta.abs() > GPU_LEARNING_TOLERANCE);
        assert!(
            reward_delta * pain_delta < 0.0,
            "reward={reward_delta}, pain={pain_delta} must oppose their inherited no-learning controls"
        );
        for tick in &after {
            backend.discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity()).unwrap();
        }
    }

    #[test]
    fn replayed_sealed_credit_is_rejected_without_blocking_a_later_tick() {
        let (genome, development, phenotype) = controlled_learning_fixture(1.0);
        let organism = alife_core::OrganismId(4_121);
        let mut backend =
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap();
        let handle = backend.insert_brain(organism, phenotype.clone()).unwrap();
        let physiology = support::test_physiology(organism.raw(), &phenotype).unwrap();
        let frame = support::perception_frame_for_profile_at_tick(
            organism.raw(),
            1_100,
            alife_core::SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let (frame, tick) =
            support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &frame).unwrap();
        let (patch, receptors) = sealed_measured_event(
            handle,
            &phenotype,
            &genome,
            &development,
            &physiology,
            &frame,
            &tick,
            1,
            nutrition_event(),
        );
        let committed = backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
        assert_eq!(
            backend.apply_sealed_outcome(handle, &patch, &receptors),
            Err(alife_core::ScaffoldContractError::LearningReplayRejected)
        );

        let next_frame = support::perception_frame_for_profile_at_tick(
            organism.raw(),
            1_102,
            alife_core::SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let (_, next_tick) =
            support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &next_frame).unwrap();
        assert_eq!(committed.output_fast_generation, 2);
        backend.discard_pending_eligibility(handle, next_tick.pending_eligibility.identity()).unwrap();
    }
}

mod memory_fast_weights {
    //! Candidate-local memory encoding, shader layout and causal GPU behavior tests.

    use crate::support;

    #[cfg(feature = "gpu-tests")]
    use alife_core::{
        BiochemistryState, BodyEventDelta, BrainGenome, Confidence, DecisionSnapshot, DevelopmentState, EndocrineDelta,
        ExperiencePatch, ExperiencePatchBuilder, ExperienceSequenceId, HomeostaticDelta, JointMotorCondition,
        JointPhysicalOutcome, MeasuredPhysiologyTransition, MemoryBank, MemoryBankConfig, NeuralActionSelection,
        NormalizedScalar, OutcomeCreditPacket, PerceptionFrameDraft, PhenotypeCompiler, PhysicalActionOutcome,
        PhysicalContactKind, PostActionOutcome, PreActionSnapshot, PredictionTargetReceipt, SemanticStateVector,
        SignedValence, Tick, Vec3f,
    };
    use alife_core::{BrainCapacityClass, DecoderHeadKind, SensorProfile};
    use alife_gpu_backend::GpuPhenotypeUpload;
    #[cfg(feature = "gpu-tests")]
    use alife_gpu_backend::{
        GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuClosedLoopTick,
    };

    #[cfg(feature = "gpu-tests")]
    fn memory_draft_from_frame(frame: &alife_core::PerceptionFrame) -> PerceptionFrameDraft {
        PerceptionFrameDraft::new(
            frame.organism_id(),
            frame.tick(),
            frame.sensor_profile(),
            frame.sensory().clone(),
            frame.body(),
            *frame.homeostasis(),
            frame.candidates().to_vec(),
            frame.profile_provenance(),
            frame.grounded_object_slots().to_vec(),
        )
        .unwrap()
    }

    #[cfg(feature = "gpu-tests")]
    fn painful_memory_patch(
        frame: &alife_core::PerceptionFrame,
        recall: &alife_core::FinalizedMemoryRecall,
        class_id: alife_core::BrainClassId,
        phenotype_hash: alife_core::PhenotypeHash,
    ) -> ExperiencePatch {
        let sequence = ExperienceSequenceId(9_001);
        let genome = BrainGenome::scaffold(0xC600_1001, class_id);
        let development = DevelopmentState::new(genome.id, frame.tick(), NormalizedScalar::new(0.35).unwrap());
        let candidate = &frame.candidates()[0];
        let selection = NeuralActionSelection {
            candidate_index: candidate.candidate_index,
            logit: 0.5,
            confidence: candidate.sensor_confidence,
            active_tiles: 8,
            active_synapses: 64,
        };
        let pre_action = PreActionSnapshot::from_neural_frame(
            sequence,
            class_id,
            phenotype_hash,
            genome.id,
            genome.schema_version,
            development,
            frame.clone(),
        )
        .unwrap();
        let decision = DecisionSnapshot::from_neural_selection(
            sequence,
            phenotype_hash,
            1,
            0,
            frame,
            selection,
            candidate.to_command(frame.organism_id(), candidate.sensor_confidence).unwrap(),
        )
        .unwrap()
        .with_finalized_memory_recall(frame, recall, 0)
        .unwrap();
        let outcome = PostActionOutcome::new(
            frame.organism_id(),
            sequence,
            Tick::new(frame.tick().raw() + 1),
            false,
            PhysicalActionOutcome {
                contact: PhysicalContactKind::None,
                target_entity: None,
                displacement: Vec3f::ZERO,
                collision_normal: None,
                energy_cost: NormalizedScalar::new(0.1).unwrap(),
            },
            HomeostaticDelta {
                drives: alife_core::DriveDelta {
                    fear: 0.7,
                    pain: 0.9,
                    brain_atp: -0.2,
                    ..alife_core::DriveDelta::zero()
                },
                hormones: EndocrineDelta::zero(),
            },
            SignedValence::new(-0.8).unwrap(),
            NormalizedScalar::new(0.0).unwrap(),
            NormalizedScalar::new(0.9).unwrap(),
            SignedValence::new(-0.2).unwrap(),
            NormalizedScalar::new(0.7).unwrap(),
        )
        .unwrap();
        ExperiencePatchBuilder::new(sequence)
            .record_pre_action(pre_action)
            .unwrap()
            .record_decision(decision)
            .unwrap()
            .record_outcome(outcome)
            .unwrap()
            .seal()
            .unwrap()
    }

    #[cfg(feature = "gpu-tests")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the fixture binds memory recall and measured pain to the matching GPU tick"
    )]
    fn painful_patch_for_gpu_tick(
        handle: alife_gpu_backend::GpuBrainHandle,
        brain: &alife_core::BrainPhenotype,
        genome: &BrainGenome,
        development: &DevelopmentState,
        physiology: &alife_core::CreaturePhenotype,
        frame: &alife_core::PerceptionFrame,
        recall: &alife_core::FinalizedMemoryRecall,
        tick: &GpuClosedLoopTick,
        sequence: ExperienceSequenceId,
    ) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
        assert_eq!(handle.organism_id(), frame.organism_id());
        assert_eq!(handle.class_id(), brain.brain_class_id());
        assert_eq!(handle.phenotype_hash(), brain.phenotype_hash());
        assert_eq!(genome.id, development.genome_id);
        let capacity = BrainCapacityClass::n512();
        assert_eq!(capacity.id(), handle.class_id());
        let compiled = PhenotypeCompiler::compile(genome, &capacity, development, brain.sensor_profile()).unwrap();
        assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());
        let candidate = &frame.candidates()[usize::from(tick.selection.candidate_index)];
        let command = candidate.to_command(frame.organism_id(), tick.selection.confidence).unwrap();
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
            sequence,
            frame.tick(),
            frame,
            tick.factorized_motor_candidates,
            &brain.candidate_decoder().factorized_motor_channels(brain).unwrap(),
            &command,
            tick.selection.candidate_index,
            tick.speech_payload.as_ref(),
            prompted,
        )
        .unwrap();
        tick.pending_eligibility.identity().joint_selection().unwrap().validate_bundle(&bundle).unwrap();
        let pre_action = PreActionSnapshot::from_neural_frame(
            sequence,
            handle.class_id(),
            handle.phenotype_hash(),
            genome.id,
            genome.schema_version,
            development.clone(),
            frame.clone(),
        )
        .unwrap();
        let decision = DecisionSnapshot::from_neural_selection(
            sequence,
            handle.phenotype_hash(),
            tick.dispatch_generation,
            tick.active_activation_side,
            frame,
            tick.selection,
            command,
        )
        .unwrap()
        .with_finalized_memory_recall(frame, recall, tick.selection.candidate_index)
        .unwrap();
        let before = BiochemistryState::new(physiology, frame.tick()).unwrap();
        let receptors = support::physiology_receptor_frame(physiology, frame.tick()).unwrap();
        assert_eq!(receptors, before.neural_receptor_frame(physiology).unwrap());
        assert!(!receptors.activations.is_empty());
        let outcome_tick = Tick::new(frame.tick().raw() + 1);
        let after = before
            .advance(outcome_tick, BodyEventDelta { damage: 0.8, energy: -0.2, ..BodyEventDelta::zero() }, physiology)
            .unwrap();
        let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
        assert_ne!(measured.homeostatic_delta, HomeostaticDelta::zero());
        let physical = PhysicalActionOutcome {
            contact: PhysicalContactKind::None,
            target_entity: None,
            displacement: Vec3f::ZERO,
            collision_normal: None,
            energy_cost: NormalizedScalar::ZERO,
        };
        let work = alife_core::CognitiveWorkReceipt::zero();
        let outcome = PostActionOutcome::new(
            frame.organism_id(),
            sequence,
            outcome_tick,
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
        let target = PredictionTargetReceipt::for_successor(
            handle.organism_id(),
            sequence,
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
            alife_core::CognitiveContextFrame::empty(handle.organism_id(), sequence, frame.tick()).unwrap(),
        )
        .unwrap();
        let credit =
            OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
        assert!(credit.modulator().homeostatic_improvement() < 0.0);
        (patch, receptors)
    }

    #[cfg(feature = "gpu-tests")]
    fn conditioned_memory_frame_with_candidate_count(
        organism_raw: u64,
        phenotype: &alife_core::BrainPhenotype,
        candidate_count: usize,
    ) -> (alife_core::PerceptionFrame, alife_core::FinalizedMemoryRecall) {
        let mut bank =
            MemoryBank::new(MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap()).unwrap();
        let first_source = support::perception_frame_for_profile_at_tick(
            organism_raw,
            900,
            SensorProfile::GroundedObjectSlotsV1,
            true,
            candidate_count,
        );
        let first_draft = memory_draft_from_frame(&first_source);
        let (first_frame, first_recall) = bank.recall_frame(&first_draft).unwrap().finalize(first_draft).unwrap();
        bank.observe_sealed_patch(&painful_memory_patch(
            &first_frame,
            &first_recall,
            phenotype.brain_class_id(),
            phenotype.phenotype_hash(),
        ))
        .unwrap();

        let probe_source = support::perception_frame_for_profile_at_tick(
            organism_raw,
            902,
            SensorProfile::GroundedObjectSlotsV1,
            true,
            candidate_count,
        );
        let probe_draft = memory_draft_from_frame(&probe_source);
        let (frame, recall) = bank.recall_frame(&probe_draft).unwrap().finalize(probe_draft).unwrap();
        assert!(frame.context().values().iter().any(|value| *value != 0.0));
        (frame, recall)
    }

    #[cfg(feature = "gpu-tests")]
    fn memory_lane_sample(frame: &alife_core::PerceptionFrame, candidate: usize, lane: u32) -> f32 {
        let row = &frame.context().values()[candidate * 16..candidate * 16 + 16];
        match lane {
            24..=31 => row[(lane - 24) as usize] * row[12],
            32..=35 => row[8 + (lane - 32) as usize] * row[13],
            _ => panic!("not a memory decoder lane: {lane}"),
        }
    }

    #[test]
    fn sealed_outcome_changes_the_selected_memory_decoder_fast_weights_immediately() {
        let capacity = BrainCapacityClass::n512();
        let genome = BrainGenome::scaffold(0xC600_0008, capacity.id());
        let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let phenotype =
            PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::GroundedObjectSlotsV1).unwrap();
        let (frame, recall) = conditioned_memory_frame_with_candidate_count(816, &phenotype, 1);
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        let mut backend = GpuClosedLoopBackend::new_required(support::scaling::bounded_profile(
            128 * 1024 * 1024,
            128 * 1024 * 1024,
            1,
            1,
        ))
        .unwrap();
        let handle = backend.insert_brain(frame.organism_id(), phenotype.clone()).unwrap();
        let physiology = support::test_physiology(0xC600_0008, &phenotype).unwrap();
        let before = backend.snapshot_brain(handle, Tick::new(frame.tick().raw() - 1)).unwrap().into_parts();
        let memory_upload = backend.prepare_memory_context_upload(handle, &frame, &recall).unwrap();
        let memory_upload =
            support::bind_chemistry_receptor_effects(memory_upload, &phenotype, &physiology, frame.tick()).unwrap();
        let input = GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &memory_upload).unwrap();
        let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
        let tick = backend.tick_memory_batch(&batch).unwrap().remove(0);
        let pending = backend.snapshot_brain(handle, frame.tick()).unwrap().into_parts();
        let staged_decoder_eligibility = if pending.active_eligibility_bank == 0 {
            &pending.decoder_eligibility_bank_1_bits
        } else {
            &pending.decoder_eligibility_bank_0_bits
        };
        let selected_family = u32::from(frame.candidates()[usize::from(tick.selection.candidate_index)].family.raw());
        let eligible_memory_rows = upload
            .decoder_eligibility_metadata
            .iter()
            .filter(|metadata| {
                metadata.decoder_head == DecoderHeadKind::MemoryContext.raw()
                    && metadata.family == selected_family
                    && memory_lane_sample(&frame, usize::from(tick.selection.candidate_index), metadata.input_lane)
                        .abs()
                        > 1.0e-6
            })
            .collect::<Vec<_>>();
        assert!(!eligible_memory_rows.is_empty());
        let staged_memory_rows = eligible_memory_rows
            .into_iter()
            .filter(|metadata| {
                f32::from_bits(staged_decoder_eligibility[metadata.eligibility_local_index as usize]).abs() > 1.0e-6
            })
            .count();
        assert!(staged_memory_rows > 0);
        let (patch, receptors) = painful_patch_for_gpu_tick(
            handle,
            &phenotype,
            &genome,
            &development,
            &physiology,
            &frame,
            &recall,
            &tick,
            ExperienceSequenceId(9_002),
        );
        let learning = backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
        assert!(learning.fast_weights_changed > 0);
        assert!(backend.pending_eligibility(handle).unwrap().is_none());
        let after = backend.snapshot_brain(handle, Tick::new(frame.tick().raw() + 1)).unwrap().into_parts();
        let before_fast =
            if before.active_weight_bank == 0 { &before.fast_bank_0_bits } else { &before.fast_bank_1_bits };
        let after_fast = if after.active_weight_bank == 0 { &after.fast_bank_0_bits } else { &after.fast_bank_1_bits };
        let changed_memory_rows = upload
            .decoder_eligibility_metadata
            .iter()
            .filter(|metadata| {
                metadata.decoder_head == DecoderHeadKind::MemoryContext.raw()
                    && metadata.family == selected_family
                    && memory_lane_sample(&frame, usize::from(tick.selection.candidate_index), metadata.input_lane)
                        .abs()
                        > 1.0e-6
            })
            .filter(|metadata| {
                before_fast[metadata.global_synapse_id as usize] != after_fast[metadata.global_synapse_id as usize]
            })
            .count();
        assert!(changed_memory_rows > 0);
    }
}
