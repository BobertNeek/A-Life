use std::collections::BTreeSet;

use super::support::{make_candidate, object_slot, phenotype_for_capacity_at_maturation};
use alife_core::{
    ActionKind, ActionTarget, BodySnapshot, BrainCapacityClass, BrainClassId, BrainPhenotype, CandidateActionFamily,
    CandidateFeatureVector, CandidateObservationRef, CompiledSynapseKind, HomeostaticSnapshot, OrganismId,
    PerceptionFrame, Pose, SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot,
    Tick, Vec3f, Velocity, WorldEntityId, CANDIDATE_FEATURE_COUNT,
};
use alife_gpu_backend::{GpuClassBucketPlan, GpuPerceptionUpload, GpuPhenotypeUpload};

pub fn compile(class_id: BrainClassId, seed: u64) -> BrainPhenotype {
    compile_profile(class_id, seed, SensorProfile::PrivilegedAffordanceV1)
}

pub fn compile_profile(class_id: BrainClassId, seed: u64, profile: SensorProfile) -> BrainPhenotype {
    phenotype_for_capacity_at_maturation(BrainCapacityClass::production_for_id(class_id).unwrap(), seed, 0.35, profile)
}

pub fn production_phenotypes() -> [BrainPhenotype; 3] {
    [BrainCapacityClass::N512_ID, BrainCapacityClass::N1024_ID, BrainCapacityClass::N2048_ID].map(|id| compile(id, 41))
}

pub fn recurrent_count(phenotype: &BrainPhenotype) -> usize {
    phenotype.synapses().iter().filter(|row| matches!(row.kind(), CompiledSynapseKind::Recurrent)).count()
}

pub fn perception_fixture() -> PerceptionFrame {
    let (organism_id, tick) = (OrganismId(7), Tick::new(0x1_0000_0007));
    let sensory =
        SensorySnapshot::new(organism_id, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
    let mut first_features = CandidateFeatureVector::zero();
    let mut second_features = CandidateFeatureVector::zero();
    for i in 0..CANDIDATE_FEATURE_COUNT {
        first_features.0[i] = i as f32 / 32.0;
        second_features.0[i] = -(i as f32) / 32.0;
    }
    let candidates = vec![
        make_candidate(
            0,
            4,
            (ActionKind::Inspect, CandidateActionFamily::Inspect),
            CandidateObservationRef::None,
            ActionTarget::NONE,
            first_features,
            (0.8, 0.1, 1, 1),
        ),
        make_candidate(
            1,
            101,
            (ActionKind::Move, CandidateActionFamily::Approach),
            CandidateObservationRef::None,
            ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1.0, 0.0, 2.0))),
            second_features,
            (0.9, 0.2, 2, 4),
        ),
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

#[test]
fn recurrent_and_decoder_views_are_a_disjoint_complete_global_partition() {
    for phenotype in production_phenotypes() {
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        let recurrent = recurrent_count(&phenotype) as u32;
        let candidate_decoder = phenotype.candidate_decoder().decoder_synapse_count();
        let total = phenotype.synapses().len() as u32;

        assert_eq!(
            (
                upload.target_offsets.len(),
                upload.target_offsets[0],
                *upload.target_offsets.last().unwrap(),
                upload.source_indices.len(),
                upload.route_indices.len(),
            ),
            (phenotype.neuron_count() as usize + 1, 0, recurrent, recurrent as usize, recurrent as usize)
        );
        assert!(upload.target_offsets.windows(2).all(|s| s[0] <= s[1]));

        let mut expected_recurrent: Vec<_> =
            phenotype.synapses().iter().filter(|r| matches!(r.kind(), CompiledSynapseKind::Recurrent)).collect();
        expected_recurrent.sort_by_key(|r| (r.target(), r.source(), r.route_index()));
        let mut expected_offsets = vec![0_u32; phenotype.neuron_count() as usize + 1];
        for row in &expected_recurrent {
            expected_offsets[row.target() as usize + 1] += 1;
        }
        for i in 1..expected_offsets.len() {
            expected_offsets[i] += expected_offsets[i - 1];
        }
        assert_eq!(upload.target_offsets, expected_offsets);
        assert_eq!(upload.source_indices, expected_recurrent.iter().map(|r| r.source()).collect::<Vec<_>>());
        assert_eq!(
            upload.route_indices,
            expected_recurrent.iter().map(|r| u32::from(r.route_index())).collect::<Vec<_>>()
        );

        let recurrent_ids: BTreeSet<u32> = (0..recurrent).collect();
        let candidate_decoder_ids: BTreeSet<u32> =
            upload.decoder_weight_indices.iter().map(|r| r.global_synapse_id).collect();
        assert!(recurrent_ids.is_disjoint(&candidate_decoder_ids));
        assert_eq!(candidate_decoder_ids, (recurrent..recurrent + candidate_decoder).collect());
        assert_eq!(
            (candidate_decoder_ids.first().copied(), candidate_decoder_ids.len()),
            (Some(recurrent), candidate_decoder as usize)
        );

        let exec_ids: BTreeSet<u32> = recurrent_ids.union(&candidate_decoder_ids).copied().collect();
        let aux_ids: BTreeSet<u32> = (recurrent + candidate_decoder..total).collect();
        assert!(exec_ids.iter().all(|&id| id < total) && exec_ids.is_disjoint(&aux_ids));
        assert_eq!(exec_ids.union(&aux_ids).copied().collect::<BTreeSet<_>>(), (0..total).collect());
        assert_eq!((upload.genetic_weights.len(), upload.alpha.len()), (total as usize, total as usize));

        let mut expected_decoders: Vec<_> = phenotype
            .synapses()
            .iter()
            .filter_map(|r| match r.kind() {
                CompiledSynapseKind::Decoder(c) => Some((r, c)),
                CompiledSynapseKind::Recurrent => None,
            })
            .collect();
        expected_decoders.sort_by_key(|(r, c)| {
            (c.head().raw(), c.family().raw(), c.input_lane(), c.motor_index(), r.source(), r.target())
        });
        for (id, compiled) in
            expected_recurrent.iter().copied().chain(expected_decoders.iter().map(|(r, _)| *r)).enumerate()
        {
            assert_eq!(
                (upload.genetic_weights[id].to_bits(), upload.alpha[id].to_bits()),
                (compiled.genetic_weight().to_bits(), compiled.alpha().to_bits())
            );
        }
        let expected_cand =
            expected_decoders.iter().copied().filter(|(_, c)| c.head() == alife_core::DecoderHeadKind::ActionCandidate);
        for (id, (row, coord)) in expected_cand.enumerate() {
            let gpu = &upload.decoder_weight_indices[id];
            assert_eq!(
                (
                    gpu.global_synapse_id,
                    gpu.input_lane,
                    gpu.motor_index,
                    gpu.reserved0,
                    upload.genetic_weights[gpu.global_synapse_id as usize].to_bits()
                ),
                (
                    recurrent + id as u32,
                    u32::from(coord.input_lane()),
                    u32::from(coord.motor_index()),
                    0,
                    row.genetic_weight().to_bits()
                )
            );
        }
    }
    assert_phenotype_upload_rejects_corruption();
}

fn assert_phenotype_upload_rejects_corruption() {
    let phenotype = production_phenotypes().into_iter().next().unwrap();
    let valid = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
    valid.validate_against(&phenotype).unwrap();
    let n = phenotype.neuron_count();
    let mutations: [&dyn Fn(&mut GpuPhenotypeUpload); 13] = [
        &|u| {
            u.genetic_weights.pop();
        },
        &|u| u.source_indices.reverse(),
        &|u| u.source_indices[0] = n,
        &|u| u.identity.phenotype_hash[0] ^= 1,
        &|u| u.gpu_layout_version += 1,
        &|u| u.route_metadata[0].projection_type_raw = u32::MAX,
        &|u| u.neuron_dynamics[0].bias_bits = f32::NAN.to_bits(),
        &|u| *u.target_offsets.last_mut().unwrap() -= 1,
        &|u| u.projections[0].synapse_count += 1,
        &|u| u.decoder_weight_indices[0].reserved0 = 1,
        &|u| u.decoder_families[0].reserved0 ^= 1,
        &|u| u.decoder_families[0].reserved1 ^= 1,
        &|u| u.extension_record_offset = 0,
    ];
    for mutate in mutations {
        let mut bad = valid.clone();
        mutate(&mut bad);
        assert!(bad.validate_against(&phenotype).is_err());
    }
}

#[test]
fn perception_upload_translates_the_validated_same_tick_frame_without_scores() {
    let capacity = BrainCapacityClass::n512();
    let profile = SensorProfile::GroundedTerrainVisionV1;
    let terrain_phenotype = compile_profile(capacity.id(), 41, profile);
    let mut terrain_bucket = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let terrain_slot = terrain_bucket.insert_phenotype(0, 7, &terrain_phenotype).unwrap();
    let frame = perception_fixture();
    let mut body = frame.body();
    body.pose.translation = Vec3f::new(4.0, 0.0, -3.0);
    let idle = make_candidate(
        0,
        ActionKind::Idle.canonical_id().raw(),
        (ActionKind::Idle, CandidateActionFamily::Idle),
        CandidateObservationRef::None,
        ActionTarget::NONE,
        CandidateFeatureVector::zero(),
        (1.0, 0.0, 1, 1),
    );
    let terrain_frame = PerceptionFrame::new(
        frame.organism_id(),
        frame.tick(),
        profile,
        frame.sensory().clone(),
        body,
        *frame.homeostasis(),
        vec![idle],
        SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, frame.tick()).unwrap(),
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
    let h = upload.header;
    assert_eq!(
        [
            h.schema_version,
            h.schema_version,
            h.class_id,
            h.slot,
            h.slot_generation,
            h.neuron_count,
            h.candidate_count,
            h.microstep_count,
            h.active_activation_side,
            h.tick_lo,
            h.tick_hi,
            h.sensory_offset,
            h.candidate_offset,
            h.brain_slot_index,
            h.dispatch_generation_lo,
            h.dispatch_generation_hi,
            h.reserved,
        ],
        [
            u32::from(capacity.execution().gpu_layout_version()),
            slot.record().schema_version,
            phenotype.brain_class_id().raw() as u32,
            0,
            7,
            512,
            2,
            u32::from(phenotype.microstep_count()),
            0,
            frame.tick().raw() as u32,
            (frame.tick().raw() >> 32) as u32,
            0,
            16,
            slot.brain_slot_index(),
            0,
            0,
            0,
        ]
    );

    let mut expected_payload = Vec::new();
    expected_payload.extend(frame.sensory().channels.as_flat_array().map(f32::to_bits));
    let b = frame.body().neural_projection(frame.sensor_profile());
    expected_payload.extend(
        [
            b.pose.translation.x,
            b.pose.translation.y,
            b.pose.translation.z,
            b.pose.rotation.x,
            b.pose.rotation.y,
            b.pose.rotation.z,
            b.pose.rotation.w,
            b.velocity.linear.x,
            b.velocity.linear.y,
            b.velocity.linear.z,
            b.velocity.angular.x,
            b.velocity.angular.y,
            b.velocity.angular.z,
        ]
        .map(f32::to_bits),
    );
    expected_payload.extend(frame.homeostasis().drives.to_array().map(f32::to_bits));
    expected_payload.extend(frame.homeostasis().hormones.to_array().map(f32::to_bits));
    let stride =
        usize::try_from(phenotype.candidate_decoder().memory_channel().unwrap().decoder_input_stride()).unwrap();
    for candidate in frame.candidates() {
        expected_payload.extend(candidate.features.0.map(f32::to_bits));
        expected_payload.extend(std::iter::repeat_n(0, stride - CANDIDATE_FEATURE_COUNT));
    }
    let language_prior = frame.sensory().language_prior_neural_lanes().map(f32::to_bits);
    assert_eq!(language_prior, [0; 256]);
    expected_payload.extend(language_prior);
    assert_eq!(expected_payload.len(), 77 + 2 * stride + 256);
    assert_eq!(upload.frame_payload_words, expected_payload);
    assert_eq!(upload.candidates.len(), 2);
    assert_visible_object_ports_packed();

    for (index, (gpu, c)) in upload.candidates.iter().zip(frame.candidates()).enumerate() {
        let expected_slot = match c.observation {
            CandidateObservationRef::None => u32::MAX,
            CandidateObservationRef::ObjectSlot(slot) => u32::from(slot),
        };
        assert_eq!(
            (
                gpu.action_id,
                gpu.kind,
                gpu.family,
                gpu.candidate_index,
                gpu.feature_offset,
                gpu.observation_slot_or_max,
                gpu.confidence_q16,
                gpu.effort_q16,
            ),
            (
                c.action_id.raw(),
                c.kind.raw() as u32,
                c.family.raw() as u32,
                index as u32,
                77 + index as u32 * stride as u32,
                expected_slot,
                (c.sensor_confidence.raw() * 65535.0).round() as u32,
                (c.required_effort.raw() * 65535.0).round() as u32,
            )
        );
    }
}

fn assert_visible_object_ports_packed() {
    use alife_core::phenotype::SensorEncoderSourceGroup;
    let capacity = BrainCapacityClass::n2048();
    let profile = SensorProfile::GroundedTerrainObjectPortsV2;
    let phenotype = compile_profile(capacity.id(), 61, profile);
    for (lane, target) in [(1, 908), (2, 909), (13, 910), (14, 911), (25, 912), (26, 913), (37, 914), (38, 915)] {
        assert!(phenotype.sensor_encoder().assignments().iter().any(|a| {
            a.source_group() == SensorEncoderSourceGroup::VisibleObject
                && a.source_index() == lane
                && a.target_neuron() == target
        }));
    }
    let mut bucket = GpuClassBucketPlan::new(capacity, 2).unwrap();
    let slot = bucket.insert_phenotype(0, 7, &phenotype).unwrap();
    let old = compile_profile(capacity.id(), 61, SensorProfile::GroundedTerrainVisionV1);
    let old_slot = bucket.insert_phenotype(1, 7, &old).unwrap();
    let base = perception_fixture();
    let mut object = object_slot(0, 9, [0.4, 0.5]);
    (object.color, object.shape) = ([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]);
    let candidate = make_candidate(
        0,
        ActionKind::Inspect.canonical_id().raw(),
        (ActionKind::Inspect, CandidateActionFamily::Inspect),
        CandidateObservationRef::ObjectSlot(0),
        ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1., 0., 2.))),
        object.candidate_features().unwrap(),
        (0.8, 0.1, 1, 1),
    );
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
