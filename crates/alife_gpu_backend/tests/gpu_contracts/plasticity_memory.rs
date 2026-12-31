mod fast_plasticity {
    //! Real-hardware tests for sealed-outcome GPU fast plasticity.
    use crate::{discard_tick, matched_chemistry_tick, sealed_event_for_tick, support};
    use alife_core::{BodyEventDelta, NormalizedScalar, OrganismId, OutcomeCreditPacket, SensorProfile};
    use alife_gpu_backend::GpuClosedLoopBackend;

    const GPU_LEARNING_TOLERANCE: f32 = 1.0e-5;

    #[test]
    fn reward_and_pain_change_the_next_decision_in_opposite_directions() {
        let (learning_genome, learning_dev, learning_pheno) = support::controlled_learning_fixture(1.0);
        let (control_genome, control_dev, control_pheno) = support::controlled_learning_fixture(0.0);
        assert_eq!(learning_pheno.neuron_count(), control_pheno.neuron_count());
        assert_eq!(learning_pheno.synapses(), control_pheno.synapses());
        let organisms = [OrganismId(4_131), OrganismId(4_132), OrganismId(4_133), OrganismId(4_134)];
        let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
        let pheno_for = |i: usize| if i.is_multiple_of(2) { &learning_pheno } else { &control_pheno };
        let handles =
            std::array::from_fn::<_, 4, _>(|i| backend.insert_brain(organisms[i], pheno_for(i).clone()).unwrap());
        let physiologies = std::array::from_fn::<_, 4, _>(|i| support::test_physiology(42, pheno_for(i)).unwrap());
        let tick_at = |backend: &mut GpuClosedLoopBackend, tick_raw| {
            let frames = organisms.map(|organism| {
                let src = support::perception_frame_for_profile_at_tick(
                    organism.raw(),
                    tick_raw,
                    SensorProfile::PrivilegedAffordanceV1,
                    true,
                    2,
                );
                // Exploration draws differ by organism. With empty recall, zero novelty
                // keeps both candidates and their sensory cues while isolating plasticity.
                let mut sensory = src.sensory().clone();
                sensory.channels.novelty_signal = NormalizedScalar::ZERO;
                alife_core::PerceptionFrame::new(
                    organism,
                    src.tick(),
                    src.sensor_profile(),
                    sensory,
                    src.body(),
                    *src.homeostasis(),
                    src.candidates().to_vec(),
                    src.profile_provenance(),
                    src.grounded_object_slots().to_vec(),
                )
                .unwrap()
            });
            let rows = std::array::from_fn::<_, 4, _>(|i| (handles[i], pheno_for(i), &physiologies[i], &frames[i]));
            matched_chemistry_tick(backend, &rows).unwrap().into_iter().unzip::<_, _, Vec<_>, Vec<_>>()
        };
        let assert_pairs_match = |ticks: &[alife_gpu_backend::GpuClosedLoopTick]| {
            for p in [0, 2] {
                assert_eq!(ticks[p].selection.candidate_index, ticks[p + 1].selection.candidate_index);
                assert!((ticks[p].selection.logit - ticks[p + 1].selection.logit).abs() <= f32::EPSILON);
            }
        };
        for exposure in 0_u64..8 {
            let (_, ticks) = tick_at(&mut backend, 1_200 + exposure * 2);
            assert_pairs_match(&ticks);
            for tick in &ticks {
                assert_eq!(backend.pending_eligibility(tick.handle).unwrap(), Some(tick.pending_eligibility));
                discard_tick(&mut backend, tick);
                assert!(backend.read_active_fast_weights_for_test(tick.handle).unwrap().iter().all(|&v| v == 0.0));
            }
        }
        let (frames, before) = tick_at(&mut backend, 1_300);
        assert_pairs_match(&before);
        let nutrition = BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() };
        let harm = BodyEventDelta { damage: 0.8, energy: -0.2, ..BodyEventDelta::zero() };
        let events = std::array::from_fn::<_, 4, _>(|i| {
            let (genome, dev) = if i.is_multiple_of(2) {
                (&learning_genome, learning_dev.clone())
            } else {
                (&control_genome, control_dev.clone())
            };
            sealed_event_for_tick(
                handles[i],
                pheno_for(i),
                genome,
                dev,
                &physiologies[i],
                &frames[i],
                None,
                &before[i],
                9,
                true,
                if i < 2 { nutrition } else { harm },
            )
        });
        assert_eq!((&events[0].1, &events[2].1), (&events[1].1, &events[3].1));
        let mod_impr = |i: usize| {
            OutcomeCreditPacket::from_sealed_patch(&events[i].0)
                .unwrap()
                .with_biochemical_receptors(&events[i].1)
                .unwrap()
                .modulator()
                .homeostatic_improvement()
        };
        assert!(mod_impr(0) > 0.0 && mod_impr(2) < 0.0);
        let batch_args = std::array::from_fn::<_, 4, _>(|i| (handles[i], &events[i].0, &events[i].1));
        let receipts = backend.apply_sealed_outcome_batch(&batch_args).unwrap();
        assert!(receipts[0].fast_weights_changed > 0 && receipts[2].fast_weights_changed > 0);
        assert_eq!(
            (
                receipts[1].fast_weights_changed,
                receipts[3].fast_weights_changed,
                receipts[1].max_abs_delta,
                receipts[3].max_abs_delta
            ),
            (0, 0, 0.0, 0.0)
        );
        let (_, after) = tick_at(&mut backend, 1_302);
        let (reward_delta, pain_delta) =
            (after[0].selection.logit - after[1].selection.logit, after[2].selection.logit - after[3].selection.logit);
        assert!(reward_delta.abs() > GPU_LEARNING_TOLERANCE && pain_delta.abs() > GPU_LEARNING_TOLERANCE);
        assert!(
            reward_delta * pain_delta < 0.0,
            "reward={reward_delta}, pain={pain_delta} must oppose their inherited no-learning controls"
        );
        for tick in &after {
            discard_tick(&mut backend, tick);
        }
    }
}

mod memory_fast_weights {
    //! Candidate-local memory encoding, shader layout and causal GPU behavior tests.
    use crate::{sealed_event_for_tick, support};
    use alife_core::{
        BodyEventDelta, BrainCapacityClass, BrainGenome, Confidence, DecisionSnapshot, DecoderHeadKind,
        DevelopmentState, EndocrineDelta, ExperiencePatch, ExperiencePatchBuilder, ExperienceSequenceId,
        HomeostaticDelta, MemoryBank, MemoryBankConfig, NeuralActionSelection, NormalizedScalar, OutcomeCreditPacket,
        PhenotypeCompiler, PhysicalActionOutcome, PhysicalContactKind, PostActionOutcome, PreActionSnapshot,
        SensorProfile, SignedValence, Tick, Vec3f,
    };
    use alife_gpu_backend::{
        GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuPhenotypeUpload,
    };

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

    fn conditioned_memory_frame(
        organism_raw: u64,
        phenotype: &alife_core::BrainPhenotype,
        candidate_count: usize,
    ) -> (alife_core::PerceptionFrame, alife_core::FinalizedMemoryRecall) {
        let mut bank =
            MemoryBank::new(MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap()).unwrap();
        let recall_at = |bank: &MemoryBank, tick_raw| {
            let src = support::perception_frame_for_profile_at_tick(
                organism_raw,
                tick_raw,
                SensorProfile::GroundedObjectSlotsV1,
                true,
                candidate_count,
            );
            let draft = support::draft_from_frame(&src).unwrap();
            bank.recall_frame(&draft).unwrap().finalize(draft).unwrap()
        };
        let (first_frame, first_recall) = recall_at(&bank, 900);
        bank.observe_sealed_patch(&painful_memory_patch(
            &first_frame,
            &first_recall,
            phenotype.brain_class_id(),
            phenotype.phenotype_hash(),
        ))
        .unwrap();
        let (frame, recall) = recall_at(&bank, 902);
        assert!(frame.context().values().iter().any(|&v| v != 0.0));
        (frame, recall)
    }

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
        let (frame, recall) = conditioned_memory_frame(816, &phenotype, 1);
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
        let tick =
            backend.tick_memory_batch(&GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap()).unwrap().remove(0);
        let pending = backend.snapshot_brain(handle, frame.tick()).unwrap().into_parts();
        let staged_dec = if pending.active_eligibility_bank == 0 {
            &pending.decoder_eligibility_bank_1_bits
        } else {
            &pending.decoder_eligibility_bank_0_bits
        };
        let sel_idx = usize::from(tick.selection.candidate_index);
        let selected_family = u32::from(frame.candidates()[sel_idx].family.raw());
        let eligible_memory_rows = upload
            .decoder_eligibility_metadata
            .iter()
            .filter(|m| {
                m.decoder_head == DecoderHeadKind::MemoryContext.raw()
                    && m.family == selected_family
                    && memory_lane_sample(&frame, sel_idx, m.input_lane).abs() > 1.0e-6
            })
            .collect::<Vec<_>>();
        assert!(!eligible_memory_rows.is_empty());
        assert!(eligible_memory_rows
            .iter()
            .any(|m| f32::from_bits(staged_dec[m.eligibility_local_index as usize]).abs() > 1.0e-6));
        let (patch, receptors) = sealed_event_for_tick(
            handle,
            &phenotype,
            &genome,
            development,
            &physiology,
            &frame,
            Some(&recall),
            &tick,
            9_002,
            false,
            BodyEventDelta { damage: 0.8, energy: -0.2, ..BodyEventDelta::zero() },
        );
        let credit =
            OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().with_biochemical_receptors(&receptors).unwrap();
        assert!(credit.modulator().homeostatic_improvement() < 0.0);
        let learning = backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
        assert!(learning.fast_weights_changed > 0 && backend.pending_eligibility(handle).unwrap().is_none());
        let after = backend.snapshot_brain(handle, Tick::new(frame.tick().raw() + 1)).unwrap().into_parts();
        let before_fast =
            if before.active_weight_bank == 0 { &before.fast_bank_0_bits } else { &before.fast_bank_1_bits };
        let after_fast = if after.active_weight_bank == 0 { &after.fast_bank_0_bits } else { &after.fast_bank_1_bits };
        assert!(eligible_memory_rows
            .iter()
            .any(|m| before_fast[m.global_synapse_id as usize] != after_fast[m.global_synapse_id as usize]));
    }
}
