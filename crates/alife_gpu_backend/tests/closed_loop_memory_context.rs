//! Candidate-local memory encoding, shader layout and causal GPU behavior tests.

mod support;

#[cfg(feature = "gpu-tests")]
use alife_core::{
    BiochemistryState, BodyEventDelta, BrainGenome, Confidence, DecisionSnapshot, DevelopmentState,
    EndocrineDelta, ExperiencePatch, ExperiencePatchBuilder, ExperienceSequenceId,
    HomeostaticDelta, JointMotorCondition, JointPhysicalOutcome, MeasuredPhysiologyTransition,
    MemoryBank, MemoryBankConfig, NeuralActionSelection, NormalizedScalar, OutcomeCreditPacket,
    PerceptionFrameDraft, PhenotypeCompiler, PhysicalActionOutcome, PhysicalContactKind,
    PostActionOutcome, PreActionSnapshot, PredictionTargetReceipt, SemanticStateVector,
    SignedValence, Tick, Vec3f,
};
use alife_core::{BrainCapacityClass, DecoderHeadKind, SensorProfile};
use alife_gpu_backend::{
    GpuBrainSlotExtensionRecord, GpuCandidateMemoryRecord, GpuMemoryChannelPlan,
    GpuMemoryContextHeader, GpuPhenotypeUpload, CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
};
#[cfg(feature = "gpu-tests")]
use alife_gpu_backend::{
    GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput,
    GpuClosedLoopTick,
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
    let development = DevelopmentState::new(
        genome.id,
        frame.tick(),
        NormalizedScalar::new(0.35).unwrap(),
    );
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
        candidate
            .to_command(frame.organism_id(), candidate.sensor_confidence)
            .unwrap(),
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
    let compiled =
        PhenotypeCompiler::compile(genome, &capacity, development, brain.sensor_profile()).unwrap();
    assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());
    let candidate = &frame.candidates()[usize::from(tick.selection.candidate_index)];
    let command = candidate
        .to_command(frame.organism_id(), tick.selection.confidence)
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
        sequence,
        frame.tick(),
        frame,
        tick.factorized_motor_candidates,
        &brain
            .candidate_decoder()
            .factorized_motor_channels(brain)
            .unwrap(),
        &command,
        tick.selection.candidate_index,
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
        .advance(
            outcome_tick,
            BodyEventDelta {
                damage: 0.8,
                energy: -0.2,
                ..BodyEventDelta::zero()
            },
            physiology,
        )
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
    .with_v11_joint(
        JointPhysicalOutcome::new(physical, Vec::new()).unwrap(),
        work,
    )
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
        alife_core::CognitiveContextFrame::empty(handle.organism_id(), sequence, frame.tick())
            .unwrap(),
    )
    .unwrap();
    let credit = OutcomeCreditPacket::from_sealed_patch(&patch)
        .unwrap()
        .with_biochemical_receptors(&receptors)
        .unwrap();
    assert!(credit.modulator().homeostatic_improvement() < 0.0);
    (patch, receptors)
}

#[cfg(feature = "gpu-tests")]
fn conditioned_memory_frame(
    organism_raw: u64,
    phenotype: &alife_core::BrainPhenotype,
) -> (
    alife_core::PerceptionFrame,
    alife_core::FinalizedMemoryRecall,
) {
    conditioned_memory_frame_with_candidate_count(organism_raw, phenotype, 2)
}

#[cfg(feature = "gpu-tests")]
fn conditioned_memory_frame_with_candidate_count(
    organism_raw: u64,
    phenotype: &alife_core::BrainPhenotype,
    candidate_count: usize,
) -> (
    alife_core::PerceptionFrame,
    alife_core::FinalizedMemoryRecall,
) {
    let mut bank = MemoryBank::new(
        MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap();
    let first_source = support::perception_frame_for_profile_at_tick(
        organism_raw,
        900,
        SensorProfile::GroundedObjectSlotsV1,
        true,
        candidate_count,
    );
    let first_draft = memory_draft_from_frame(&first_source);
    let (first_frame, first_recall) = bank
        .recall_frame(&first_draft)
        .unwrap()
        .finalize(first_draft)
        .unwrap();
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
    let (frame, recall) = bank
        .recall_frame(&probe_draft)
        .unwrap()
        .finalize(probe_draft)
        .unwrap();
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

fn wgsl_struct_members_and_size(source: &str, name: &str) -> (Vec<String>, u32) {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("memory context WGSL must validate");
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing WGSL struct {name}"));
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("{name} is not a WGSL struct");
    };
    assert_eq!(layouter[handle].size, *span, "{name} reflected size");
    (
        members
            .iter()
            .map(|member| member.name.clone().unwrap())
            .collect(),
        *span,
    )
}

#[test]
fn candidate_memory_records_have_the_frozen_host_layout() {
    assert_eq!(std::mem::size_of::<GpuCandidateMemoryRecord>(), 64);
    assert_eq!(std::mem::size_of::<GpuMemoryContextHeader>(), 64);
    assert_eq!(std::mem::size_of::<GpuBrainSlotExtensionRecord>(), 80);
    assert_eq!(std::mem::size_of::<GpuMemoryChannelPlan>(), 32);
    assert_eq!(std::mem::align_of::<GpuCandidateMemoryRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuMemoryContextHeader>(), 16);
    assert_eq!(std::mem::align_of::<GpuMemoryChannelPlan>(), 16);
    assert_eq!(
        std::mem::offset_of!(GpuCandidateMemoryRecord, target_latent),
        16,
    );
    assert_eq!(
        std::mem::offset_of!(GpuCandidateMemoryRecord, family_value),
        48,
    );
    assert_eq!(
        std::mem::offset_of!(GpuMemoryContextHeader, brain_slot_index),
        48,
    );
    assert_eq!(
        std::mem::offset_of!(GpuMemoryContextHeader, decoder_learning_input_offset),
        52,
    );
    assert_eq!(
        std::mem::offset_of!(GpuMemoryContextHeader, perception_header_index),
        56,
    );
    assert_eq!(
        std::mem::offset_of!(GpuMemoryChannelPlan, max_candidate_gain),
        16,
    );
    assert_eq!(std::mem::offset_of!(GpuMemoryChannelPlan, reserved), 24);
}

#[test]
fn memory_wgsl_struct_lane_order_matches_the_host_abi() {
    let (members, size) =
        wgsl_struct_members_and_size(CLOSED_LOOP_MEMORY_CONTEXT_WGSL, "GpuCandidateMemoryRecord");
    assert_eq!(
        members,
        [
            "candidate_index",
            "target_confidence",
            "family_confidence",
            "source_counts_packed",
            "target_latent",
            "family_value",
        ]
    );
    assert_eq!(size, 64);

    let (members, size) =
        wgsl_struct_members_and_size(CLOSED_LOOP_MEMORY_CONTEXT_WGSL, "GpuMemoryContextHeader");
    assert_eq!(
        members,
        [
            "schema_version",
            "class_id",
            "slot",
            "slot_generation",
            "tick_lo",
            "tick_hi",
            "candidate_count",
            "memory_context_offset",
            "candidate_offset",
            "profile_id",
            "profile_schema_version",
            "sensory_abi_version",
            "brain_slot_index",
            "decoder_learning_input_offset",
            "perception_header_index",
            "neural_receptor_effects_offset",
        ]
    );
    assert_eq!(size, 64);

    let (members, size) =
        wgsl_struct_members_and_size(CLOSED_LOOP_MEMORY_CONTEXT_WGSL, "GpuMemoryChannelPlan");
    assert_eq!(
        members,
        [
            "schema_version",
            "target_latent_lane_start",
            "family_value_lane_start",
            "decoder_input_stride",
            "max_candidate_gain",
            "memory_decoder_synapse_count",
            "reserved",
        ]
    );
    assert_eq!(size, 32);
}

#[test]
fn phenotype_upload_owns_a_complete_family_major_memory_weight_map() {
    for (capacity, expected_memory_rows) in [
        (BrainCapacityClass::n512(), 96_usize),
        (BrainCapacityClass::n1024(), 96),
        (BrainCapacityClass::n2048(), 4_096),
    ] {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            capacity,
            0xC600_0001,
            0.35,
            SensorProfile::GroundedObjectSlotsV1,
        );
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        assert_eq!(upload.memory_channel_plans.len(), 1);
        let plan = upload.memory_channel_plans[0];
        assert_eq!(plan.target_latent_lane_start, 24);
        assert_eq!(plan.family_value_lane_start, 32);
        assert_eq!(plan.decoder_input_stride, 36);
        assert_eq!(
            plan.memory_decoder_synapse_count as usize,
            expected_memory_rows,
        );
        assert_eq!(upload.memory_weight_indices.len(), expected_memory_rows);
        assert_eq!(
            upload
                .decoder_eligibility_metadata
                .iter()
                .filter(|row| row.decoder_head == DecoderHeadKind::MemoryContext.raw())
                .count(),
            expected_memory_rows,
        );

        let rows_per_family = expected_memory_rows / 8;
        let recurrent = upload.source_indices.len() as u32;
        let mut unique = std::collections::BTreeSet::new();
        for family in 0_u32..8 {
            for &local_synapse in &upload.memory_weight_indices
                [family as usize * rows_per_family..(family as usize + 1) * rows_per_family]
            {
                assert!(unique.insert(local_synapse));
                assert!(local_synapse >= recurrent);
                let metadata =
                    upload.decoder_eligibility_metadata[(local_synapse - recurrent) as usize];
                assert_eq!(metadata.global_synapse_id, local_synapse);
                assert_eq!(metadata.decoder_head, DecoderHeadKind::MemoryContext.raw());
                assert_eq!(metadata.family, family);
                assert!((24..36).contains(&metadata.input_lane));
            }
        }
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn memory_decoder_eligibility_matches_a_real_gpu_finite_difference() {
    pollster::block_on(async {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n512(),
            0xC600_0007,
            0.35,
            SensorProfile::GroundedObjectSlotsV1,
        );
        let (frame, recall) = conditioned_memory_frame(815, &phenotype);
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        let family = u32::from(frame.candidates()[0].family.raw());
        let metadata = upload
            .decoder_eligibility_metadata
            .iter()
            .find(|metadata| {
                metadata.decoder_head == DecoderHeadKind::MemoryContext.raw()
                    && metadata.family == family
                    && memory_lane_sample(&frame, 0, metadata.input_lane).abs() > 1.0e-4
                    && (memory_lane_sample(&frame, 0, metadata.input_lane)
                        - memory_lane_sample(&frame, 1, metadata.input_lane))
                    .abs()
                        > 1.0e-4
            })
            .copied()
            .expect("conditioned target must expose a differentiating memory lane");
        let sample_0 = memory_lane_sample(&frame, 0, metadata.input_lane);
        let sample_1 = memory_lane_sample(&frame, 1, metadata.input_lane);
        let epsilon = 1.0e-3 * (sample_0 - sample_1).signum();

        let mut baseline = support::GpuPipelineFixture::new(&phenotype).await;
        baseline.set_decoder_genetic_weights_zeroed(true);
        baseline.set_genetic_weight_for_slot(0, metadata.global_synapse_id, 0.0);
        let (base_pending, _) = baseline
            .run_memory_frame_keep_pending(&frame, &recall)
            .await;

        let mut perturbed = support::GpuPipelineFixture::new(&phenotype).await;
        perturbed.set_decoder_genetic_weights_zeroed(true);
        perturbed.set_genetic_weight_for_slot(0, metadata.global_synapse_id, epsilon);
        let (perturbed_pending, _) = perturbed
            .run_memory_frame_keep_pending(&frame, &recall)
            .await;
        assert_eq!(base_pending.result.record.status, 1);
        assert_eq!(perturbed_pending.result.record.status, 1);
        assert_eq!(base_pending.result.record.candidate_index, 0);
        assert_eq!(perturbed_pending.result.record.candidate_index, 0);

        let finite_difference = (f32::from_bits(perturbed_pending.result.record.logit_bits)
            - f32::from_bits(base_pending.result.record.logit_bits))
            / epsilon;
        let words = perturbed.read_all_mutable_words().await;
        let range = &perturbed
            .slot_for_test(0)
            .word_ranges()
            .decoder_eligibility_bank_1_words;
        let actual_eligibility =
            f32::from_bits(words[range.start as usize + metadata.eligibility_local_index as usize]);
        let expected_derivative = sample_0.clamp(-1.0, 1.0);
        assert!((finite_difference - expected_derivative).abs() <= 2.0e-3);
        assert!((actual_eligibility - expected_derivative).abs() <= 1.0e-6);
        assert_ne!(actual_eligibility, 0.0);

        baseline.discard_pending_for_slot(0, &base_pending.pending);
        perturbed.discard_pending_for_slot(0, &perturbed_pending.pending);
    });
}

#[cfg(feature = "gpu-tests")]
#[test]
fn sealed_outcome_changes_the_selected_memory_decoder_fast_weights_immediately() {
    let capacity = BrainCapacityClass::n512();
    let genome = BrainGenome::scaffold(0xC600_0008, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let (frame, recall) = conditioned_memory_frame_with_candidate_count(816, &phenotype, 1);
    let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
    let mut backend = GpuClosedLoopBackend::new_required(support::scaling::bounded_profile(
        128 * 1024 * 1024,
        128 * 1024 * 1024,
        1,
        1,
    ))
    .unwrap();
    let handle = backend
        .insert_brain(frame.organism_id(), phenotype.clone())
        .unwrap();
    let physiology = support::test_physiology(0xC600_0008, &phenotype).unwrap();
    let before = backend
        .snapshot_brain(handle, Tick::new(frame.tick().raw() - 1))
        .unwrap()
        .into_parts();
    let memory_upload = backend
        .prepare_memory_context_upload(handle, &frame, &recall)
        .unwrap();
    let memory_upload = support::bind_chemistry_receptor_effects(
        memory_upload,
        &phenotype,
        &physiology,
        frame.tick(),
    )
    .unwrap();
    let input = GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &memory_upload).unwrap();
    let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
    let tick = backend.tick_memory_batch(&batch).unwrap().remove(0);
    let pending = backend
        .snapshot_brain(handle, frame.tick())
        .unwrap()
        .into_parts();
    let staged_decoder_eligibility = if pending.active_eligibility_bank == 0 {
        &pending.decoder_eligibility_bank_1_bits
    } else {
        &pending.decoder_eligibility_bank_0_bits
    };
    let selected_family = u32::from(
        frame.candidates()[usize::from(tick.selection.candidate_index)]
            .family
            .raw(),
    );
    let eligible_memory_rows = upload
        .decoder_eligibility_metadata
        .iter()
        .filter(|metadata| {
            metadata.decoder_head == DecoderHeadKind::MemoryContext.raw()
                && metadata.family == selected_family
                && memory_lane_sample(
                    &frame,
                    usize::from(tick.selection.candidate_index),
                    metadata.input_lane,
                )
                .abs()
                    > 1.0e-6
        })
        .collect::<Vec<_>>();
    assert!(!eligible_memory_rows.is_empty());
    let staged_memory_rows = eligible_memory_rows
        .into_iter()
        .filter(|metadata| {
            f32::from_bits(staged_decoder_eligibility[metadata.eligibility_local_index as usize])
                .abs()
                > 1.0e-6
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
    let learning = backend
        .apply_sealed_outcome(handle, &patch, &receptors)
        .unwrap();
    assert!(learning.fast_weights_changed > 0);
    assert!(backend.pending_eligibility(handle).unwrap().is_none());
    let after = backend
        .snapshot_brain(handle, Tick::new(frame.tick().raw() + 1))
        .unwrap()
        .into_parts();
    let before_fast = if before.active_weight_bank == 0 {
        &before.fast_bank_0_bits
    } else {
        &before.fast_bank_1_bits
    };
    let after_fast = if after.active_weight_bank == 0 {
        &after.fast_bank_0_bits
    } else {
        &after.fast_bank_1_bits
    };
    let changed_memory_rows = upload
        .decoder_eligibility_metadata
        .iter()
        .filter(|metadata| {
            metadata.decoder_head == DecoderHeadKind::MemoryContext.raw()
                && metadata.family == selected_family
                && memory_lane_sample(
                    &frame,
                    usize::from(tick.selection.candidate_index),
                    metadata.input_lane,
                )
                .abs()
                    > 1.0e-6
        })
        .filter(|metadata| {
            before_fast[metadata.global_synapse_id as usize]
                != after_fast[metadata.global_synapse_id as usize]
        })
        .count();
    assert!(changed_memory_rows > 0);
}
