#![cfg(feature = "gpu-tests")]

use alife_core::{
    BrainCapacityClass, DecoderHeadKind, OrganismId, ScaffoldContractError, SensorProfile,
};
use alife_gpu_backend::{
    GpuClosedLoopBackend, GpuEligibilityDiscardRecord, GpuLearningHeader,
    GpuPendingEligibilityRecord, GpuPhenotypeUpload, CLOSED_LOOP_ELIGIBILITY_WGSL,
    GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
};

mod support;

fn range_words(words: &[u32], range: &std::ops::Range<u32>) -> Vec<u32> {
    words[range.start as usize..range.end as usize].to_vec()
}

#[test]
fn learning_header_and_pending_record_have_the_exact_shared_abi() {
    assert_eq!(std::mem::size_of::<GpuLearningHeader>(), 80);
    assert_eq!(std::mem::align_of::<GpuLearningHeader>(), 16);
    assert_eq!(
        std::mem::offset_of!(GpuLearningHeader, brain_slot_index),
        16
    );
    assert_eq!(std::mem::offset_of!(GpuLearningHeader, outcome_offset), 48);
    assert_eq!(
        std::mem::offset_of!(GpuLearningHeader, decoder_input_stride),
        60
    );
    assert_eq!(
        std::mem::offset_of!(GpuLearningHeader, pending_eligibility_offset),
        64
    );

    assert_eq!(std::mem::size_of::<GpuPendingEligibilityRecord>(), 144);
    assert_eq!(std::mem::align_of::<GpuPendingEligibilityRecord>(), 16);
    assert_eq!(
        std::mem::offset_of!(GpuPendingEligibilityRecord, frame_digest),
        72
    );
    assert_eq!(
        std::mem::offset_of!(GpuPendingEligibilityRecord, candidate_index_and_family),
        104
    );
    assert_eq!(std::mem::size_of::<GpuEligibilityDiscardRecord>(), 48);
    assert_eq!(std::mem::align_of::<GpuEligibilityDiscardRecord>(), 16);
    assert_eq!(
        std::mem::offset_of!(GpuEligibilityDiscardRecord, active_eligibility_generation),
        24
    );
    assert_eq!(
        std::mem::offset_of!(GpuEligibilityDiscardRecord, transaction_generation),
        40
    );
    assert_eq!(
        std::mem::size_of::<alife_gpu_backend::GpuSelectionRecord>(),
        64
    );
    assert_eq!(
        std::mem::size_of::<alife_gpu_backend::GpuSpeechPayloadRecord>(),
        16
    );
    assert_eq!(GPU_CLOSED_LOOP_TICK_READBACK_BYTES, 80);
    assert_eq!(
        GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
        std::mem::size_of::<alife_gpu_backend::GpuSelectionRecord>()
            + std::mem::size_of::<alife_gpu_backend::GpuSpeechPayloadRecord>(),
    );
}

#[test]
fn eligibility_shader_parses_and_exposes_the_transaction_entries() {
    let module = naga::front::wgsl::parse_str(CLOSED_LOOP_ELIGIBILITY_WGSL)
        .expect("eligibility WGSL must parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("eligibility WGSL must validate");
    let entries = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        entries,
        [
            "accumulate_decoder_eligibility",
            "accumulate_recurrent_eligibility",
            "discard_pending_eligibility_arrays",
            "finalize_discard_pending_eligibility",
            "finalize_pending_eligibility",
            "prevalidate_eligibility",
        ]
        .into_iter()
        .collect()
    );

    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    for (name, expected_span, expected_fields) in [
        (
            "GpuLearningHeader",
            80,
            vec![
                ("schema_version", 0),
                ("class_id", 4),
                ("slot", 8),
                ("slot_generation", 12),
                ("brain_slot_index", 16),
                ("active_activation_side", 20),
                ("dispatch_generation_lo", 24),
                ("dispatch_generation_hi", 28),
                ("candidate_count", 32),
                ("candidate_offset", 36),
                ("decoder_learning_input_offset", 40),
                ("selection_offset", 44),
                ("outcome_offset", 48),
                ("recurrent_synapse_count", 52),
                ("decoder_synapse_count", 56),
                ("decoder_input_stride", 60),
                ("pending_eligibility_offset", 64),
                ("scheduled_tile_visits", 68),
                ("scheduled_synapse_ops", 72),
                ("scheduled_work_checksum", 76),
            ],
        ),
        (
            "GpuPlasticityReceptorRecord",
            64,
            vec![
                ("eligibility_decay", 0),
                ("learning_rate", 4),
                ("sleep_replay_rate", 8),
                ("normalization_rate", 12),
                ("receptor_weights", 16),
                ("fast_min", 48),
                ("fast_max", 52),
                ("reserved", 56),
            ],
        ),
        (
            "GpuPendingEligibilityRecord",
            144,
            vec![
                ("schema_version", 0),
                ("slot", 4),
                ("slot_generation", 8),
                ("active_activation_side", 12),
                ("phenotype_hash", 16),
                ("organism_id", 48),
                ("dispatch_generation", 56),
                ("originating_tick", 64),
                ("frame_digest", 72),
                ("candidate_index_and_family", 104),
                ("action_id", 108),
                ("candidate_feature_digest", 112),
                ("active_eligibility_generation", 128),
                ("staging_eligibility_generation", 136),
            ],
        ),
    ] {
        let (handle, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing reflected {name}"));
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("{name} is not a struct");
        };
        assert_eq!(*span, expected_span, "{name} declared span");
        assert_eq!(
            layouter[handle].size, expected_span,
            "{name} reflected size"
        );
        assert_eq!(members.len(), expected_fields.len(), "{name} member count");
        for (member, (field, offset)) in members.iter().zip(expected_fields) {
            assert_eq!(member.name.as_deref(), Some(field), "{name} field name");
            assert_eq!(member.offset, offset, "{name}.{field} offset");
        }
    }
}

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
    let handle = backend
        .insert_brain(OrganismId(1), phenotype.clone())
        .unwrap();
    let first_frame = support::perception_frame(1, true, 2);
    let first =
        support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &first_frame)
            .unwrap()
            .1;
    assert_eq!(
        first.compact_readback_bytes,
        GPU_CLOSED_LOOP_TICK_READBACK_BYTES
    );
    assert_eq!(
        backend.pending_eligibility(handle).unwrap(),
        Some(first.pending_eligibility)
    );
    let blocked_frame = support::perception_frame_for_profile_at_tick(
        1,
        2,
        SensorProfile::PrivilegedAffordanceV1,
        false,
        2,
    );
    assert_eq!(
        support::tick_with_receptors(
            &mut backend,
            handle,
            &phenotype,
            &physiology,
            &blocked_frame,
        )
        .unwrap_err(),
        ScaffoldContractError::LearningReplayRejected
    );

    let discard = backend
        .discard_pending_eligibility(handle, first.pending_eligibility.identity())
        .unwrap();
    assert_eq!(
        discard.discarded_staging_generation,
        first
            .pending_eligibility
            .identity()
            .staging_eligibility_generation()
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
        support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &second_frame)
            .unwrap()
            .1;
    assert_eq!(
        second
            .pending_eligibility
            .identity()
            .active_eligibility_generation(),
        first
            .pending_eligibility
            .identity()
            .active_eligibility_generation()
    );
    backend
        .discard_pending_eligibility(handle, second.pending_eligibility.identity())
        .unwrap();
}

#[test]
fn action_decoder_eligibility_matches_a_real_gpu_finite_difference() {
    pollster::block_on(async {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n512(),
            0xB300_1001,
            0.35,
            SensorProfile::GroundedObjectSlotsV1,
        );
        let frame = support::perception_frame_for_profile_at_tick(
            1,
            916,
            SensorProfile::GroundedObjectSlotsV1,
            true,
            2,
        );
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        let family = u32::from(frame.candidates()[0].family.raw());

        let mut baseline = support::GpuPipelineFixture::new(&phenotype).await;
        baseline.set_decoder_genetic_weights_zeroed(true);
        let base_pending = baseline.run_slot_keep_pending(0, &frame).await;
        assert_eq!(base_pending.result.record.status, 1);
        assert_eq!(base_pending.result.record.candidate_index, 0);
        let base_words = baseline.read_all_mutable_words().await;
        let base_ranges = baseline.slot_for_test(0).word_ranges();
        let activation_range = if base_pending.pending.active_activation_side == 0 {
            &base_ranges.activation_a_words
        } else {
            &base_ranges.activation_b_words
        };
        let activations = range_words(&base_words, activation_range)
            .into_iter()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        let metadata = upload
            .decoder_eligibility_metadata
            .iter()
            .find(|metadata| {
                metadata.decoder_head == DecoderHeadKind::ActionCandidate.raw()
                    && metadata.family == family
                    && metadata.input_lane < 24
                    && activations[metadata.motor_index as usize].abs() > 1.0e-4
                    && (frame.candidates()[0].features.0[metadata.input_lane as usize]
                        - frame.candidates()[1].features.0[metadata.input_lane as usize])
                        .abs()
                        > 1.0e-4
            })
            .copied()
            .expect("grounded candidates must expose a differentiating action lane");
        let motor = activations[metadata.motor_index as usize];
        let feature_0 = frame.candidates()[0].features.0[metadata.input_lane as usize];
        let feature_1 = frame.candidates()[1].features.0[metadata.input_lane as usize];
        let epsilon = 1.0e-3 * (motor * (feature_0 - feature_1)).signum();

        let mut perturbed = support::GpuPipelineFixture::new(&phenotype).await;
        perturbed.set_decoder_genetic_weights_zeroed(true);
        perturbed.set_genetic_weight_for_slot(0, metadata.global_synapse_id, epsilon);
        let perturbed_pending = perturbed.run_slot_keep_pending(0, &frame).await;
        assert_eq!(perturbed_pending.result.record.status, 1);
        assert_eq!(perturbed_pending.result.record.candidate_index, 0);

        let finite_difference = (f32::from_bits(perturbed_pending.result.record.logit_bits)
            - f32::from_bits(base_pending.result.record.logit_bits))
            / epsilon;
        let perturbed_words = perturbed.read_all_mutable_words().await;
        let eligibility_range = &perturbed
            .slot_for_test(0)
            .word_ranges()
            .decoder_eligibility_bank_1_words;
        let actual_eligibility = f32::from_bits(
            perturbed_words
                [eligibility_range.start as usize + metadata.eligibility_local_index as usize],
        );
        let expected_derivative = (motor * feature_0).clamp(-1.0, 1.0);
        assert!((finite_difference - expected_derivative).abs() <= 2.0e-3);
        assert!((actual_eligibility - expected_derivative).abs() <= 1.0e-6);

        baseline.discard_pending_for_slot(0, &base_pending.pending);
        perturbed.discard_pending_for_slot(0, &perturbed_pending.pending);
    });
}
