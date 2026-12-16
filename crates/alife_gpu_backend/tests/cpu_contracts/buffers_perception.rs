use alife_core::CANDIDATE_FEATURE_COUNT;
use alife_gpu_backend::{GpuClassBucketPlan, GpuClosedLoopError, GpuPerceptionUpload};

use std::ops::Range;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, BodySnapshot, BrainCapacityClass, BrainClassId, BrainGenome,
    BrainPhenotype, CandidateActionFamily, CandidateFeatureVector, CandidateObservationRef, CompiledSynapseKind,
    Confidence, DevelopmentState, DurationTicks, HomeostaticSnapshot, NormalizedScalar, OrganismId, PerceptionFrame,
    PhenotypeCompiler, Pose, SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels,
    SensorySnapshot, Tick, Vec3f, Velocity, WorldEntityId,
};

pub fn compile(class_id: BrainClassId, seed: u64) -> BrainPhenotype {
    compile_profile(class_id, seed, SensorProfile::PrivilegedAffordanceV1)
}

pub fn compile_profile(class_id: BrainClassId, seed: u64, profile: SensorProfile) -> BrainPhenotype {
    let capacity = BrainCapacityClass::production_for_id(class_id).unwrap();
    let genome = BrainGenome::scaffold(seed, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    PhenotypeCompiler::compile(&genome, &capacity, &development, profile).unwrap()
}

pub fn production_phenotypes() -> [BrainPhenotype; 3] {
    [
        compile(BrainCapacityClass::N512_ID, 41),
        compile(BrainCapacityClass::N1024_ID, 41),
        compile(BrainCapacityClass::N2048_ID, 41),
    ]
}

pub fn recurrent_count(phenotype: &BrainPhenotype) -> usize {
    phenotype.synapses().iter().filter(|row| matches!(row.kind(), CompiledSynapseKind::Recurrent)).count()
}

pub fn ranges_are_disjoint(left: Range<u32>, right: Range<u32>) -> bool {
    left.end <= right.start || right.end <= left.start
}

pub fn perception_fixture() -> PerceptionFrame {
    let organism_id = OrganismId(7);
    let tick = Tick::new(0x1_0000_0007);
    let sensory =
        SensorySnapshot::new(organism_id, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
    let mut first_features = CandidateFeatureVector::zero();
    let mut second_features = CandidateFeatureVector::zero();
    for (index, value) in first_features.0.iter_mut().enumerate() {
        *value = index as f32 / 32.0;
    }
    for (index, value) in second_features.0.iter_mut().enumerate() {
        *value = -(index as f32) / 32.0;
    }
    let candidates = vec![
        ActionCandidate::new(
            0,
            ActionId(4),
            ActionKind::Inspect,
            CandidateActionFamily::Inspect,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            first_features,
            Confidence::new(0.8).unwrap(),
            NormalizedScalar::new(0.1).unwrap(),
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap(),
        ActionCandidate::new(
            1,
            ActionId(101),
            ActionKind::Move,
            CandidateActionFamily::Approach,
            CandidateObservationRef::None,
            ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1.0, 0.0, 2.0))),
            second_features,
            Confidence::new(0.9).unwrap(),
            NormalizedScalar::new(0.2).unwrap(),
            DurationTicks::new(2),
            DurationTicks::new(4),
        )
        .unwrap(),
    ];
    PerceptionFrame::new(
        organism_id,
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory,
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(SensorProfile::PrivilegedAffordanceV1, SensoryAbiVersion::CURRENT, tick).unwrap(),
        Vec::new(),
    )
    .unwrap()
}

use std::collections::BTreeSet;

use alife_gpu_backend::GpuPhenotypeUpload;

#[test]
fn recurrent_and_decoder_views_are_a_disjoint_complete_global_partition() {
    for phenotype in production_phenotypes() {
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        let recurrent = recurrent_count(&phenotype) as u32;
        let candidate_decoder = phenotype.candidate_decoder().decoder_synapse_count();
        let total = phenotype.synapses().len() as u32;

        assert_eq!(upload.target_offsets.len(), phenotype.neuron_count() as usize + 1);
        assert_eq!(upload.target_offsets[0], 0);
        assert_eq!(*upload.target_offsets.last().unwrap(), recurrent);
        assert!(upload.target_offsets.windows(2).all(|span| span[0] <= span[1]));
        assert_eq!(upload.source_indices.len(), recurrent as usize);
        assert_eq!(upload.route_indices.len(), recurrent as usize);

        let mut expected_recurrent = phenotype
            .synapses()
            .iter()
            .filter(|row| matches!(row.kind(), CompiledSynapseKind::Recurrent))
            .collect::<Vec<_>>();
        expected_recurrent.sort_by_key(|row| (row.target(), row.source(), row.route_index()));
        let mut expected_target_offsets = vec![0_u32; phenotype.neuron_count() as usize + 1];
        for row in &expected_recurrent {
            expected_target_offsets[row.target() as usize + 1] += 1;
        }
        for index in 1..expected_target_offsets.len() {
            expected_target_offsets[index] += expected_target_offsets[index - 1];
        }
        assert_eq!(upload.target_offsets, expected_target_offsets);
        assert_eq!(upload.source_indices, expected_recurrent.iter().map(|row| row.source()).collect::<Vec<_>>());
        assert_eq!(
            upload.route_indices,
            expected_recurrent.iter().map(|row| u32::from(row.route_index())).collect::<Vec<_>>()
        );

        let recurrent_ids: BTreeSet<u32> = (0..recurrent).collect();
        let candidate_decoder_ids: BTreeSet<u32> =
            upload.decoder_weight_indices.iter().map(|row| row.global_synapse_id).collect();
        assert!(recurrent_ids.is_disjoint(&candidate_decoder_ids));
        assert_eq!(candidate_decoder_ids.first().copied(), Some(recurrent));
        assert_eq!(candidate_decoder_ids.len(), candidate_decoder as usize);
        assert_eq!(candidate_decoder_ids, (recurrent..recurrent + candidate_decoder).collect(),);

        let candidate_execution_ids: BTreeSet<u32> = recurrent_ids.union(&candidate_decoder_ids).copied().collect();
        assert!(candidate_execution_ids.iter().all(|id| *id < total));
        let auxiliary_ids: BTreeSet<u32> = (recurrent + candidate_decoder..total).collect::<BTreeSet<_>>();
        assert!(candidate_execution_ids.is_disjoint(&auxiliary_ids));
        assert_eq!(
            candidate_execution_ids.union(&auxiliary_ids).copied().collect::<BTreeSet<_>>(),
            (0..total).collect(),
        );
        assert_eq!(total as usize, upload.genetic_weights.len());
        assert_eq!(total as usize, upload.alpha.len());

        let mut expected_all_decoders = phenotype
            .synapses()
            .iter()
            .filter_map(|row| match row.kind() {
                CompiledSynapseKind::Decoder(coordinate) => Some((row, coordinate)),
                CompiledSynapseKind::Recurrent => None,
            })
            .collect::<Vec<_>>();
        expected_all_decoders.sort_by_key(|(row, coordinate)| {
            (
                coordinate.head().raw(),
                coordinate.family().raw(),
                coordinate.input_lane(),
                coordinate.motor_index(),
                row.source(),
                row.target(),
            )
        });
        let expected = expected_recurrent
            .iter()
            .copied()
            .chain(expected_all_decoders.iter().map(|(row, _)| *row))
            .collect::<Vec<_>>();
        for (global_id, compiled) in expected.iter().enumerate() {
            assert_eq!(upload.genetic_weights[global_id].to_bits(), compiled.genetic_weight().to_bits());
            assert_eq!(upload.alpha[global_id].to_bits(), compiled.alpha().to_bits());
        }
        let expected_candidate_decoders = expected_all_decoders
            .iter()
            .copied()
            .filter(|(_, coordinate)| coordinate.head() == alife_core::DecoderHeadKind::ActionCandidate)
            .collect::<Vec<_>>();
        for (global_id, (row, coordinate)) in expected_candidate_decoders.iter().enumerate() {
            let gpu = &upload.decoder_weight_indices[global_id];
            assert_eq!(gpu.global_synapse_id, recurrent + global_id as u32);
            assert_eq!(gpu.input_lane, u32::from(coordinate.input_lane()));
            assert_eq!(gpu.motor_index, u32::from(coordinate.motor_index()));
            assert_eq!(gpu.reserved0, 0);
            assert_eq!(
                upload.genetic_weights[gpu.global_synapse_id as usize].to_bits(),
                row.genetic_weight().to_bits()
            );
        }
    }
    assert_phenotype_upload_rejects_corruption();
}

fn assert_phenotype_upload_rejects_corruption() {
    let phenotype = production_phenotypes().into_iter().next().unwrap();
    let valid = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
    valid.validate_against(&phenotype).unwrap();

    let mut count = valid.clone();
    count.genetic_weights.pop();
    assert!(count.validate_against(&phenotype).is_err());

    let mut order = valid.clone();
    order.source_indices.reverse();
    assert!(order.validate_against(&phenotype).is_err());

    let mut range = valid.clone();
    range.source_indices[0] = phenotype.neuron_count();
    assert!(range.validate_against(&phenotype).is_err());

    let mut identity = valid.clone();
    identity.identity.phenotype_hash[0] ^= 1;
    assert!(identity.validate_against(&phenotype).is_err());

    let mut layout_version = valid.clone();
    layout_version.gpu_layout_version += 1;
    assert!(layout_version.validate_against(&phenotype).is_err());

    let mut enum_raw = valid.clone();
    enum_raw.route_metadata[0].projection_type_raw = u32::MAX;
    assert!(enum_raw.validate_against(&phenotype).is_err());

    let mut nonfinite = valid.clone();
    nonfinite.neuron_dynamics[0].bias_bits = f32::NAN.to_bits();
    assert!(nonfinite.validate_against(&phenotype).is_err());

    let mut target_offsets = valid.clone();
    *target_offsets.target_offsets.last_mut().unwrap() -= 1;
    assert!(target_offsets.validate_against(&phenotype).is_err());

    let mut provenance_range = valid.clone();
    provenance_range.projections[0].synapse_count += 1;
    assert!(provenance_range.validate_against(&phenotype).is_err());

    let mut reserved = valid.clone();
    reserved.decoder_weight_indices[0].reserved0 = 1;
    assert!(reserved.validate_against(&phenotype).is_err());

    let mut innate_mask = valid.clone();
    innate_mask.decoder_families[0].reserved0 ^= 1;
    assert!(innate_mask.validate_against(&phenotype).is_err());

    let mut innate_gain = valid.clone();
    innate_gain.decoder_families[0].reserved1 ^= 1;
    assert!(innate_gain.validate_against(&phenotype).is_err());

    let mut sentinel = valid;
    sentinel.extension_record_offset = 0;
    assert!(sentinel.validate_against(&phenotype).is_err());
}

#[test]
fn perception_upload_translates_the_validated_same_tick_frame_without_scores() {
    let capacity = BrainCapacityClass::n512();
    let terrain_phenotype = compile_profile(capacity.id(), 41, alife_core::SensorProfile::GroundedTerrainVisionV1);
    let mut terrain_bucket = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let terrain_slot = terrain_bucket.insert_phenotype(0, 7, &terrain_phenotype).unwrap();
    let frame = perception_fixture();
    let mut body = frame.body();
    body.pose.translation = alife_core::Vec3f::new(4.0, 0.0, -3.0);
    let profile = alife_core::SensorProfile::GroundedTerrainVisionV1;
    let terrain_frame = alife_core::PerceptionFrame::new(
        frame.organism_id(),
        frame.tick(),
        profile,
        frame.sensory().clone(),
        body,
        *frame.homeostasis(),
        vec![alife_core::ActionCandidate::new(
            0,
            alife_core::ActionKind::Idle.canonical_id(),
            alife_core::ActionKind::Idle,
            alife_core::CandidateActionFamily::Idle,
            CandidateObservationRef::None,
            alife_core::ActionTarget::NONE,
            alife_core::CandidateFeatureVector::zero(),
            alife_core::Confidence::new(1.0).unwrap(),
            alife_core::NormalizedScalar::new(0.0).unwrap(),
            alife_core::DurationTicks::new(1),
            alife_core::DurationTicks::new(1),
        )
        .unwrap()],
        alife_core::SensorProfileProvenance::new(profile, alife_core::SensoryAbiVersion::CURRENT, frame.tick())
            .unwrap(),
        vec![],
    )
    .unwrap();
    let terrain_upload = GpuPerceptionUpload::try_from_frame(&terrain_frame, &terrain_slot, 0).unwrap();
    let body_offset = terrain_frame.sensory().channels.as_flat_array().len();
    assert_eq!(&terrain_upload.frame_payload_words[body_offset..body_offset + 3], &[0, 0, 0]);
    assert_eq!(terrain_frame.body(), body);
    let phenotype = compile(capacity.id(), 41);
    let mut bucket = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let slot = bucket.insert_phenotype(0, 7, &phenotype).unwrap();
    let upload = GpuPerceptionUpload::try_from_frame(&frame, &slot, 0).unwrap();

    assert_eq!(upload.header.schema_version, u32::from(capacity.execution().gpu_layout_version()));
    assert_eq!(upload.header.schema_version, slot.record().schema_version);
    assert_eq!(upload.header.class_id, phenotype.brain_class_id().raw() as u32);
    assert_eq!(upload.header.slot, 0);
    assert_eq!(upload.header.slot_generation, 7);
    assert_eq!(upload.header.neuron_count, 512);
    assert_eq!(upload.header.candidate_count, 2);
    assert_eq!(upload.header.microstep_count, u32::from(phenotype.microstep_count()));
    assert_eq!(upload.header.active_activation_side, 0);
    assert_eq!(upload.header.tick_lo, frame.tick().raw() as u32);
    assert_eq!(upload.header.tick_hi, (frame.tick().raw() >> 32) as u32);
    assert_eq!(upload.header.sensory_offset, 0);
    assert_eq!(upload.header.candidate_offset, 16);
    assert_eq!(upload.header.brain_slot_index, slot.brain_slot_index());
    assert_eq!(upload.header.dispatch_generation_lo, 0);
    assert_eq!(upload.header.dispatch_generation_hi, 0);
    assert_eq!(upload.header.reserved, 0);

    let mut expected_payload = Vec::new();
    expected_payload.extend(frame.sensory().channels.as_flat_array().map(f32::to_bits));
    let body = frame.body().neural_projection(frame.sensor_profile());
    expected_payload.extend(
        [
            body.pose.translation.x,
            body.pose.translation.y,
            body.pose.translation.z,
            body.pose.rotation.x,
            body.pose.rotation.y,
            body.pose.rotation.z,
            body.pose.rotation.w,
            body.velocity.linear.x,
            body.velocity.linear.y,
            body.velocity.linear.z,
            body.velocity.angular.x,
            body.velocity.angular.y,
            body.velocity.angular.z,
        ]
        .map(f32::to_bits),
    );
    expected_payload.extend(frame.homeostasis().drives.to_array().map(f32::to_bits));
    expected_payload.extend(frame.homeostasis().hormones.to_array().map(f32::to_bits));
    let decoder_input_stride =
        usize::try_from(phenotype.candidate_decoder().memory_channel().unwrap().decoder_input_stride()).unwrap();
    for candidate in frame.candidates() {
        expected_payload.extend(candidate.features.0.map(f32::to_bits));
        expected_payload.extend(std::iter::repeat_n(0, decoder_input_stride - CANDIDATE_FEATURE_COUNT));
    }
    let language_prior = frame.sensory().language_prior_neural_lanes().map(f32::to_bits);
    assert_eq!(language_prior, [0; 256]);
    expected_payload.extend(language_prior);
    assert_eq!(expected_payload.len(), 77 + 2 * decoder_input_stride + 256);
    assert_eq!(upload.frame_payload_words, expected_payload);
    assert_eq!(upload.candidates.len(), 2);
    assert_visible_object_ports_packed();

    for (index, (gpu, candidate)) in upload.candidates.iter().zip(frame.candidates()).enumerate() {
        assert_eq!(gpu.action_id, candidate.action_id.raw());
        assert_eq!(gpu.kind, candidate.kind.raw() as u32);
        assert_eq!(gpu.family, candidate.family.raw() as u32);
        assert_eq!(gpu.candidate_index, index as u32);
        assert_eq!(gpu.feature_offset, 77 + index as u32 * decoder_input_stride as u32);
        let expected_slot = match candidate.observation {
            CandidateObservationRef::None => u32::MAX,
            CandidateObservationRef::ObjectSlot(slot) => u32::from(slot),
        };
        assert_eq!(gpu.observation_slot_or_max, expected_slot);
        assert_eq!(gpu.confidence_q16, (candidate.sensor_confidence.raw() * 65535.0).round() as u32);
        assert_eq!(gpu.effort_q16, (candidate.required_effort.raw() * 65535.0).round() as u32);
    }
}

#[test]
fn dynamic_upload_validation_rejects_activation_side_offsets_counts_and_reserved_words() {
    let capacity = BrainCapacityClass::n512();
    let phenotype = compile(capacity.id(), 41);
    let mut bucket = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let slot = bucket.insert_phenotype(0, 7, &phenotype).unwrap();
    let frame = perception_fixture();
    let valid = GpuPerceptionUpload::try_from_frame(&frame, &slot, 0).unwrap();
    valid.validate_against(&frame, &slot).unwrap();

    let mut activation = valid.clone();
    activation.header.active_activation_side = 2;
    assert!(activation.validate_against(&frame, &slot).is_err());

    let mut layout = valid.clone();
    layout.header.schema_version += 1;
    assert_eq!(layout.validate_against(&frame, &slot).unwrap_err(), GpuClosedLoopError::LayoutMismatch);

    let mut candidate_offset = valid.clone();
    candidate_offset.header.candidate_offset = 15;
    assert!(candidate_offset.validate_against(&frame, &slot).is_err());

    let mut feature_offset = valid.clone();
    feature_offset.candidates[0].feature_offset = 76;
    assert!(feature_offset.validate_against(&frame, &slot).is_err());

    let mut count = valid.clone();
    count.header.candidate_count += 1;
    assert!(count.validate_against(&frame, &slot).is_err());

    let mut reserved = valid;
    reserved.header.reserved = 1;
    assert!(reserved.validate_against(&frame, &slot).is_err());

    let mut action = GpuPerceptionUpload::try_from_frame(&frame, &slot, 0).unwrap();
    action.candidates[0].action_id ^= 1;
    assert!(action.validate_against(&frame, &slot).is_err());

    let mut nonfinite_payload = GpuPerceptionUpload::try_from_frame(&frame, &slot, 0).unwrap();
    nonfinite_payload.frame_payload_words[77] = f32::NAN.to_bits();
    assert!(nonfinite_payload.validate_against(&frame, &slot).is_err());
}

fn assert_visible_object_ports_packed() {
    use alife_core::{
        ActionCandidate, ActionKind, ActionTarget, CandidateActionFamily, Confidence, DurationTicks,
        GroundedObjectSlotV1, NormalizedScalar, PerceptionFrame, SensorProfile, SensorProfileProvenance,
        SensoryAbiVersion, TrackedObjectId, Vec3f, WorldEntityId,
    };
    let capacity = BrainCapacityClass::n2048();
    let profile = SensorProfile::GroundedTerrainObjectPortsV2;
    let phenotype = compile_profile(capacity.id(), 61, profile);
    use alife_core::phenotype::SensorEncoderSourceGroup;
    for (lane, target) in [(1, 908), (2, 909), (13, 910), (14, 911), (25, 912), (26, 913), (37, 914), (38, 915)] {
        assert!(phenotype
            .sensor_encoder()
            .assignments()
            .iter()
            .any(|a| a.source_group() == SensorEncoderSourceGroup::VisibleObject
                && a.source_index() == lane
                && a.target_neuron() == target));
    }
    let mut bucket = GpuClassBucketPlan::new(capacity, 2).unwrap();
    let slot = bucket.insert_phenotype(0, 7, &phenotype).unwrap();
    let old = compile_profile(capacity.id(), 61, SensorProfile::GroundedTerrainVisionV1);
    let old_slot = bucket.insert_phenotype(1, 7, &old).unwrap();
    let base = perception_fixture();
    let object = GroundedObjectSlotV1 {
        slot_index: 0,
        tracked_object_id: TrackedObjectId(9),
        bearing: [0.4, 0.5],
        distance: 0.25,
        relative_velocity: [0.; 3],
        color: [0.1, 0.2, 0.3],
        material: [0.; 3],
        shape: [0.4, 0.5, 0.6],
        chemical: [0.; 3],
        contact: 0.,
        proprioception: [0.; 2],
        temperature: 0.,
        terrain: [0.; 2],
        confidence: Confidence::new(0.8).unwrap(),
    };
    let candidate = ActionCandidate::new(
        0,
        ActionKind::Inspect.canonical_id(),
        ActionKind::Inspect,
        CandidateActionFamily::Inspect,
        CandidateObservationRef::ObjectSlot(0),
        ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1., 0., 2.))),
        object.candidate_features().unwrap(),
        Confidence::new(0.8).unwrap(),
        NormalizedScalar::new(0.1).unwrap(),
        DurationTicks::new(1),
        DurationTicks::new(1),
    )
    .unwrap();
    let frame = PerceptionFrame::new(
        base.organism_id(),
        base.tick(),
        profile,
        base.sensory().clone(),
        base.body(),
        *base.homeostasis(),
        vec![candidate],
        SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, base.tick()).unwrap(),
        vec![object],
    )
    .unwrap();
    assert!(GpuPerceptionUpload::try_from_frame(&frame, &old_slot, 0).is_err());
    let upload = GpuPerceptionUpload::try_from_frame(&frame, &slot, 0).unwrap();
    let expected =
        alife_core::visible_object_neural::visible_object_neural_lanes(profile, frame.grounded_object_slots()).unwrap();
    assert_eq!(
        &upload.frame_payload_words[upload.frame_payload_words.len() - expected.len()..],
        &expected.map(f32::to_bits)
    );
    assert_ne!(phenotype.phenotype_hash(), old.phenotype_hash());
}

#[test]
fn double_banked_learning_layout_and_bucket_plan_contracts() {
    use alife_gpu_backend::{
        pack_replay_eligibility_sample, unpack_replay_eligibility_sample, GpuBrainSlotExtensionRecord,
        GpuDecoderEligibilityMetadata, GpuPlasticityReceptorRecord, GpuReplayCaptureIdentityRecord,
        GpuReplayEventRecord, GpuSleepParameterRecord, GpuSlotLearningStateRecord, GpuSynapseLearningMetadata,
        GPU_NO_EXTENSION_SENTINEL,
    };
    let capacity = BrainCapacityClass::n512();
    let phenotype = compile_profile(capacity.id(), 0xB002, SensorProfile::GroundedObjectSlotsV1);
    let mut plan = GpuClassBucketPlan::new(capacity, 2).unwrap();
    let slot0 = plan.insert_phenotype(0, 1, &phenotype).unwrap();
    let slot1 = plan.insert_phenotype(1, 2, &phenotype).unwrap();
    assert_eq!(plan.insert_phenotype(0, 3, &phenotype).unwrap_err(), GpuClosedLoopError::StaleOrForeignHandle);
    let mut other = GpuClassBucketPlan::new(capacity, 2).unwrap();
    let foreign = other.insert_phenotype(0, 1, &phenotype).unwrap();
    assert_eq!(slot0.record(), foreign.record());
    assert_ne!(slot0, foreign);
    assert_ne!(slot0.word_ranges().extension_words.start, slot1.word_ranges().extension_words.start);

    let single = GpuClassBucketPlan::for_phenotype(&phenotype).unwrap();
    let receipt = single.slot_allocation_receipt().unwrap();
    assert!(receipt.logical_slot_commit_bytes > 0);

    let ranges = slot0.word_ranges();
    let synapses = phenotype.synapses().len();
    let recurrent = phenotype.budgets().global.recurrent_synapses as usize;
    let decoder = synapses - recurrent;
    let exec = capacity.execution();
    let max_synapses = exec.max_total_synapses() as usize;
    let max_recurrent = exec.max_recurrent_synapses() as usize;
    let max_decoder = exec.max_action_decoder_synapses().saturating_add(exec.max_memory_decoder_synapses()) as usize;
    assert!(synapses <= max_synapses && recurrent <= max_recurrent && decoder <= max_decoder);
    assert_eq!(ranges.genetic_weight_words.len(), max_synapses);
    assert_eq!(ranges.lifetime_weight_words.len(), max_synapses);
    assert_eq!(ranges.lifetime_weight_bank_1_words.len(), max_synapses);
    assert_eq!(ranges.fast_weight_words.len(), max_synapses);
    assert_eq!(ranges.fast_weight_bank_1_words.len(), max_synapses);
    assert_eq!(ranges.recurrent_eligibility_words.len(), max_recurrent);
    assert_eq!(ranges.recurrent_eligibility_bank_1_words.len(), max_recurrent);
    assert_eq!(ranges.decoder_eligibility_words.len(), max_decoder);
    assert_eq!(ranges.decoder_eligibility_bank_1_words.len(), max_decoder);
    assert!(ranges_are_disjoint(ranges.fast_weight_words.clone(), ranges.fast_weight_bank_1_words.clone()));
    assert_ne!(slot0.record().extension_record_offset, GPU_NO_EXTENSION_SENTINEL);
    assert_eq!(std::mem::size_of::<GpuBrainSlotExtensionRecord>(), 80);
    assert_eq!(std::mem::size_of::<GpuSynapseLearningMetadata>(), 32);
    assert_eq!(std::mem::size_of::<GpuDecoderEligibilityMetadata>(), 32);
    assert_eq!(std::mem::size_of::<GpuPlasticityReceptorRecord>(), 64);
    assert_eq!(std::mem::size_of::<GpuSleepParameterRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuReplayEventRecord>(), 112);
    assert_eq!(std::mem::size_of::<GpuSlotLearningStateRecord>(), 96);
    assert_eq!(std::mem::size_of::<GpuReplayCaptureIdentityRecord>(), 32);
    assert_eq!(unpack_replay_eligibility_sample(pack_replay_eligibility_sample(7, -12_345)), (7, -12_345));
}
