use std::ops::Range;

use alife_core::BrainCapacityClass;
use alife_gpu_backend::{
    GpuClassBucketPlan, GpuClosedLoopError, GpuDecoderFamilyRecord, GpuDecoderPlanRecord,
    GpuEncoderPlanRecord, GPU_JOINT_SELECTION_V1_MARKER,
};

use super::support::{compile, ranges_are_disjoint};

#[test]
fn packed_plan_records_relocate_every_nested_offset_to_shared_word_bases() {
    let capacity = BrainCapacityClass::n512();
    let phenotype = compile(capacity.id(), 41);
    let mut bucket = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let slot = bucket.insert_phenotype(0, 7, &phenotype).unwrap();
    let ranges = slot.word_ranges();
    let words = bucket.immutable_plan_words();

    let encoder_start = ranges.encoder_plan_words.start as usize;
    let encoder =
        GpuEncoderPlanRecord::from_words(&words[encoder_start..encoder_start + 8]).unwrap();
    assert_eq!(
        encoder.assignment_offset,
        ranges.encoder_assignment_words.start
    );
    assert_eq!(
        encoder.target_offsets_offset,
        ranges.encoder_target_offset_words.start
    );

    let decoder_start = ranges.decoder_plan_words.start as usize;
    let decoder =
        GpuDecoderPlanRecord::from_words(&words[decoder_start..decoder_start + 8]).unwrap();
    assert_eq!(decoder.family_offset, ranges.decoder_family_words.start);
    assert_eq!(slot.record().decoder_family_offset, decoder.family_offset);

    let mut local_weight_cursor = 0_u32;
    for family_index in 0..slot.typed_counts().decoder_families {
        let start = ranges.decoder_family_words.start as usize + family_index * 8;
        let family = GpuDecoderFamilyRecord::from_words(&words[start..start + 8]).unwrap();
        assert_eq!(
            family.weight_index_start,
            ranges.decoder_weight_index_words.start + local_weight_cursor * 4
        );
        assert_eq!(family.weight_index_count, family.decoder_synapse_count);
        local_weight_cursor += family.decoder_synapse_count;
    }
    assert_eq!(
        local_weight_cursor as usize,
        slot.typed_counts().decoder_weight_indices
    );
}

#[test]
fn two_slots_cover_pairwise_disjoint_ranges_in_each_shared_heap() {
    let capacity = BrainCapacityClass::n512();
    let first = compile(capacity.id(), 41);
    let second = compile(capacity.id(), 42);
    let mut bucket = GpuClassBucketPlan::new(capacity, 2).unwrap();
    let left = bucket.insert_phenotype(0, 7, &first).unwrap();
    let right = bucket.insert_phenotype(1, 9, &second).unwrap();

    for (slot, phenotype) in [(&left, &first), (&right, &second)] {
        assert_eq!(
            phenotype
                .candidate_decoder()
                .factorized_motor_channels(phenotype)
                .unwrap(),
            vec![alife_core::MotorChannel::Locomotion],
        );
        // Reserved lanes carry locomotion mask, vNext plan offset, and vNext state offset.
        assert_eq!(
            slot.record().reserved,
            [
                GPU_JOINT_SELECTION_V1_MARKER | 1,
                slot.word_ranges().vnext_plan_words.start,
                slot.word_ranges().vnext_state_words.start,
            ]
        );
    }
    assert_eq!(
        left.record().extension_record_offset,
        left.word_ranges().extension_words.start
    );
    assert_eq!(
        right.record().extension_record_offset,
        right.word_ranges().extension_words.start
    );
    assert_ne!(
        left.record().extension_record_offset,
        right.record().extension_record_offset
    );
    assert_eq!(left.brain_slot_index(), 0);
    assert_eq!(right.brain_slot_index(), 1);
    assert_ne!(
        left.identity().phenotype_hash,
        right.identity().phenotype_hash
    );

    let mut plan = plan_ranges(left.word_ranges());
    plan.extend(plan_ranges(right.word_ranges()));
    assert_pairwise_disjoint(&plan);
    assert_exact_heap_coverage(&plan, bucket.immutable_plan_words().len());
    let weights = [
        left.word_ranges().genetic_weight_words.clone(),
        left.word_ranges().alpha_words.clone(),
        right.word_ranges().genetic_weight_words.clone(),
        right.word_ranges().alpha_words.clone(),
    ];
    assert_pairwise_disjoint(&weights);
    assert_exact_heap_coverage(&weights, bucket.immutable_weight_words().len());
    let mut mutable = mutable_ranges(left.word_ranges());
    mutable.extend(mutable_ranges(right.word_ranges()));
    assert_pairwise_disjoint(&mutable);
    assert_exact_heap_coverage(&mutable, bucket.mutable_state_words().len());
    bucket.validate().unwrap();
}

#[test]
fn same_class_slot_generation_and_phenotype_handle_from_another_bucket_is_rejected() {
    let capacity = BrainCapacityClass::n512();
    let phenotype = compile(capacity.id(), 41);
    let filler = compile(capacity.id(), 42);
    let mut left = GpuClassBucketPlan::new(capacity, 2).unwrap();
    let mut right = GpuClassBucketPlan::new(capacity, 2).unwrap();
    left.insert_phenotype(1, 99, &filler).unwrap();
    let left_handle = left.insert_phenotype(0, 7, &phenotype).unwrap();
    let foreign_handle = right.insert_phenotype(0, 7, &phenotype).unwrap();
    let left_before = left.fast_weights(&left_handle).unwrap().to_vec();
    let right_before = right.fast_weights(&foreign_handle).unwrap().to_vec();

    assert_eq!(
        left.fast_weights_mut(&foreign_handle).unwrap_err(),
        GpuClosedLoopError::StaleOrForeignHandle
    );
    assert_eq!(left.fast_weights(&left_handle).unwrap(), left_before);
    assert_eq!(right.fast_weights(&foreign_handle).unwrap(), right_before);
}

fn plan_ranges(ranges: &alife_gpu_backend::GpuSlotWordRanges) -> Vec<Range<u32>> {
    vec![
        ranges.encoder_plan_words.clone(),
        ranges.encoder_assignment_words.clone(),
        ranges.encoder_target_offset_words.clone(),
        ranges.neuron_dynamics_words.clone(),
        ranges.projection_words.clone(),
        ranges.route_metadata_words.clone(),
        ranges.target_offset_words.clone(),
        ranges.source_index_words.clone(),
        ranges.route_index_words.clone(),
        ranges.decoder_plan_words.clone(),
        ranges.decoder_family_words.clone(),
        ranges.decoder_weight_index_words.clone(),
        ranges.memory_channel_plan_words.clone(),
        ranges.memory_weight_index_words.clone(),
        ranges.receptor_words.clone(),
        ranges.synapse_learning_metadata_words.clone(),
        ranges.decoder_eligibility_metadata_words.clone(),
        ranges.replay_plan_identity_words.clone(),
        ranges.sleep_parameter_words.clone(),
        ranges.dendritic_branch_words.clone(),
        ranges.vnext_plan_words.clone(),
    ]
}

fn mutable_ranges(ranges: &alife_gpu_backend::GpuSlotWordRanges) -> Vec<Range<u32>> {
    vec![
        ranges.activation_a_words.clone(),
        ranges.activation_b_words.clone(),
        ranges.accumulator_words.clone(),
        ranges.homeostasis_words.clone(),
        ranges.lifetime_weight_words.clone(),
        ranges.fast_weight_words.clone(),
        ranges.recurrent_eligibility_words.clone(),
        ranges.decoder_eligibility_words.clone(),
        ranges.lifetime_weight_bank_1_words.clone(),
        ranges.fast_weight_bank_1_words.clone(),
        ranges.recurrent_eligibility_bank_1_words.clone(),
        ranges.decoder_eligibility_bank_1_words.clone(),
        ranges.encoded_input_words.clone(),
        ranges.candidate_logit_words.clone(),
        ranges.diagnostic_words.clone(),
        ranges.selection_words.clone(),
        ranges.speech_payload_words.clone(),
        ranges.extension_words.clone(),
        ranges.learning_state_words.clone(),
        ranges.pending_eligibility_words.clone(),
        ranges.replay_event_words.clone(),
        ranges.replay_sample_words.clone(),
        ranges.replay_span_words.clone(),
        ranges.vnext_state_words.clone(),
    ]
}

fn assert_pairwise_disjoint(ranges: &[Range<u32>]) {
    for (index, left) in ranges.iter().enumerate() {
        assert!(left.start <= left.end);
        for right in &ranges[index + 1..] {
            assert!(
                ranges_are_disjoint(left.clone(), right.clone()),
                "{left:?} overlaps {right:?}"
            );
        }
    }
}

fn assert_exact_heap_coverage(ranges: &[Range<u32>], heap_words: usize) {
    let mut sorted = ranges.to_vec();
    sorted.sort_by_key(|range| range.start);
    let mut cursor = 0_u32;
    for range in sorted {
        assert_eq!(range.start, cursor, "gap or overlap before {range:?}");
        cursor = range.end;
    }
    assert_eq!(cursor as usize, heap_words);
}
