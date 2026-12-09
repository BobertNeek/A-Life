#![cfg(feature = "gpu-tests")]

mod support;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, BodySnapshot, CandidateActionFamily,
    CandidateFeatureVector, CandidateObservationRef, Confidence, DurationTicks,
    HomeostaticSnapshot, NormalizedScalar, OrganismId, PerceptionFrame, Pose, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, Vec3f,
    Velocity, WorldEntityId,
};
use alife_gpu_backend::GPU_CLOSED_LOOP_TICK_READBACK_BYTES;

use support::{CompactSelection, GpuFrameResult, GpuPipelineFixture};

fn two_candidate_frame(organism_raw: u64, tick_raw: u64, sensory: [f32; 2]) -> PerceptionFrame {
    two_candidate_frame_with_transport(organism_raw, tick_raw, sensory, false)
}

fn two_candidate_frame_with_transport(
    organism_raw: u64,
    tick_raw: u64,
    sensory: [f32; 2],
    alternate_transport: bool,
) -> PerceptionFrame {
    let organism_id = OrganismId(organism_raw);
    let tick = Tick::new(tick_raw);
    let mut channels = SensoryChannels::ZERO;
    channels.visual_affordance[0] = sensory[0].clamp(0.0, 1.0);
    channels.visual_affordance[1] = sensory[1].clamp(0.0, 1.0);
    let sensory_snapshot =
        SensorySnapshot::new(organism_id, tick, Vec3f::ZERO, channels, Default::default()).unwrap();
    let candidates = [
        (ActionKind::Idle, CandidateActionFamily::Idle),
        (ActionKind::Inspect, CandidateActionFamily::Inspect),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (kind, family))| {
        let mut features = CandidateFeatureVector::zero();
        features.0[0] = 1.0;
        features.0[1] = if index == 0 { -0.5 } else { 0.75 };
        let observation = CandidateObservationRef::None;
        let target = if alternate_transport {
            ActionTarget::new(
                Some(WorldEntityId(900 + index as u64)),
                Some(Vec3f::new(index as f32, 0.0, 1.0)),
            )
        } else {
            ActionTarget::NONE
        };
        ActionCandidate::new(
            index as u16,
            if alternate_transport {
                ActionId(700 + index as u32)
            } else {
                kind.canonical_id()
            },
            kind,
            family,
            observation,
            target,
            features,
            Confidence::new(if alternate_transport { 0.6 } else { 0.8 }).unwrap(),
            NormalizedScalar::new(if alternate_transport { 0.3 } else { 0.1 }).unwrap(),
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap()
    })
    .collect();
    PerceptionFrame::new(
        organism_id,
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory_snapshot,
        BodySnapshot {
            pose: Pose::IDENTITY,
            velocity: Velocity::ZERO,
        },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(
            SensorProfile::PrivilegedAffordanceV1,
            SensoryAbiVersion::CURRENT,
            tick,
        )
        .unwrap(),
        Vec::new(),
    )
    .unwrap()
}

fn assert_base_frames_differ_only_in_sensory_and_transport_identity(
    first: &PerceptionFrame,
    second: &PerceptionFrame,
) {
    assert_ne!(first.organism_id(), second.organism_id());
    assert_eq!(first.tick(), second.tick());
    assert_eq!(first.sensor_profile(), second.sensor_profile());
    assert_eq!(first.body(), second.body());
    assert_eq!(first.homeostasis(), second.homeostasis());
    assert_eq!(first.context(), second.context());
    assert_eq!(first.candidates(), second.candidates());
    assert_eq!(first.sensory().abi_version, second.sensory().abi_version);
    assert_eq!(first.sensory().tick, second.sensory().tick);
    assert_eq!(
        first.sensory().observer_position,
        second.sensory().observer_position
    );
    assert_eq!(
        first.sensory().context_streams,
        second.sensory().context_streams
    );
    assert_eq!(
        first.sensory().social_context,
        second.sensory().social_context
    );
    assert_eq!(
        first.sensory().language_context,
        second.sensory().language_context
    );
    assert_eq!(
        first.sensory().semantic_context,
        second.sensory().semantic_context
    );
    assert_eq!(
        first.sensory().gaussian_context,
        second.sensory().gaussian_context
    );
    assert_ne!(first.sensory().channels, second.sensory().channels);
}

fn assert_compact_selection(result: &GpuFrameResult) -> CompactSelection {
    assert_eq!(
        result.compact_readback_bytes,
        GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64
    );
    assert!(result.selection.logit.is_finite());
    assert_eq!(result.selection.status, 1);
    result.selection
}

#[test]
fn same_candidates_different_sensory_frames_change_gpu_logits() {
    pollster::block_on(async {
        let phenotype = support::controlled_sensory_n512_phenotype();
        let mut gpu = GpuPipelineFixture::new(&phenotype).await;
        gpu.configure_controlled_sensory_path_and_decoder(&phenotype);
        let first_frame = two_candidate_frame(7, 77, [0.9, 0.0]);
        let second_frame = two_candidate_frame(9, 77, [0.0, 0.9]);
        assert_base_frames_differ_only_in_sensory_and_transport_identity(
            &first_frame,
            &second_frame,
        );
        assert_eq!(first_frame.candidates(), second_frame.candidates());
        let [first, second] = gpu.run_frame_pair([&first_frame, &second_frame]).await;
        assert_eq!(first.adapter_identity, second.adapter_identity);
        assert_eq!(
            first.selection.dispatch_generation,
            second.selection.dispatch_generation
        );
        assert_ne!(
            assert_compact_selection(&first).logit.to_bits(),
            assert_compact_selection(&second).logit.to_bits()
        );
    });
}

#[test]
fn lesioning_motor_weights_changes_gpu_selection() {
    pollster::block_on(async {
        let phenotype = support::controlled_n512_phenotype_at_maturation(0.2);
        let frame = two_candidate_frame(7, 77, [0.8, -0.3]);
        let mut gpu = GpuPipelineFixture::new(&phenotype).await;
        let adapter = gpu.adapter_identity().to_owned();
        gpu.configure_controlled_motor_loop_and_decoder(&phenotype, true);
        let before = gpu.run_frame(&frame).await.selection;
        assert_eq!(before.candidate_index, 1);
        gpu.restore_mutable_checkpoint();
        gpu.configure_controlled_motor_loop_and_decoder(&phenotype, true);
        let lesion = gpu.lesion_decoder_genetic_weights();
        assert_eq!(lesion.adapter_identity, adapter);
        assert_eq!(lesion.changed_ranges.len(), 3);
        assert!(lesion
            .changed_ranges
            .iter()
            .all(|range| range.start < range.end));
        assert!(lesion
            .changed_ranges
            .windows(2)
            .all(|pair| pair[0].end <= pair[1].start));
        let after = gpu.run_frame(&frame).await.selection;
        assert_eq!(after.candidate_index, 0);
        assert_ne!(before.candidate_index, after.candidate_index);
    });
}

#[test]
fn all_non_finite_logits_fail_closed_with_explicit_status() {
    pollster::block_on(async {
        let phenotype = support::n512_phenotype(4101);
        let mut gpu = GpuPipelineFixture::new(&phenotype).await;
        gpu.set_decoder_genetic_weights_non_finite();
        let result = gpu
            .run_frame(&two_candidate_frame(7, 99, [0.8, -0.3]))
            .await;
        assert_eq!(result.selection.status, 2);
        assert_eq!(result.selection.candidate_index, u32::MAX);
        assert_eq!(result.selection.logit.to_bits(), 0.0_f32.to_bits());
        assert_eq!(result.selection.confidence_q16, 0);
        assert_ne!(result.selection.dispatch_generation, 0);
        assert_ne!(result.selection.dispatch_generation, 99);
        assert_eq!(
            result.compact_readback_bytes,
            GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64
        );
        assert_eq!(result.record.slot, 0);
        assert_eq!(result.record.slot_generation, 7);
        assert_eq!(result.record.finite_rejections, 2);
        assert_eq!(result.record.active_activation_side, 1);
        let expected =
            support::expected_cadence_counts(&phenotype, u32::from(phenotype.microstep_count()));
        assert_eq!(
            (result.record.active_tiles, result.record.active_synapses),
            expected
        );
    });
}

#[test]
fn active_weight_bank_selector_changes_gpu_behavior_without_mutating_either_fast_bank() {
    pollster::block_on(async {
        let phenotype = support::controlled_n512_phenotype_at_maturation(0.5);
        let frame = two_candidate_frame(7, 77, [0.65, -0.25]);
        let mut gpu = GpuPipelineFixture::new(&phenotype).await;

        let synapse = gpu.configure_controlled_fast_bank_decoder(&phenotype, 1.0, -1.0);
        gpu.set_active_weight_bank(0, 0);
        let bank_zero_before = gpu.read_fast_bank_pair(0, synapse).await;
        assert_eq!(bank_zero_before, [1.0_f32.to_bits(), (-1.0_f32).to_bits()]);
        let bank_zero_result = gpu.run_frame(&frame).await.selection;
        let bank_zero_after = gpu.read_fast_bank_pair(0, synapse).await;
        assert_eq!(bank_zero_before, bank_zero_after);

        gpu.restore_mutable_checkpoint();
        let restored_synapse = gpu.configure_controlled_fast_bank_decoder(&phenotype, 1.0, -1.0);
        assert_eq!(restored_synapse, synapse);
        gpu.set_active_weight_bank(0, 1);
        let bank_one_before = gpu.read_fast_bank_pair(0, synapse).await;
        assert_eq!(bank_one_before, [1.0_f32.to_bits(), (-1.0_f32).to_bits()]);
        let bank_one_result = gpu.run_frame(&frame).await.selection;
        let bank_one_after = gpu.read_fast_bank_pair(0, synapse).await;
        assert_eq!(bank_one_before, bank_one_after);

        assert_ne!(
            (
                bank_zero_result.candidate_index,
                bank_zero_result.logit.to_bits()
            ),
            (
                bank_one_result.candidate_index,
                bank_one_result.logit.to_bits()
            )
        );
    });
}
