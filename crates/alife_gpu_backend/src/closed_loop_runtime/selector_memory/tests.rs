use super::*;
use bytemuck::Zeroable;

#[test]
fn r86_memory_order_matches_the_uploaded_map_and_decoder_metadata() {
    let inputs: alife_core::PhenotypeCompilerInputs = serde_json::from_slice(include_bytes!(
        "../../../../../assets/founders/standard-n2048-r86/compiler-inputs.json"
    ))
    .unwrap();
    let brain = alife_core::PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
    let upload = crate::GpuPhenotypeUpload::try_from(&brain).unwrap();
    // Canonical speech precedes memory. In device order memory precedes speech.
    let canonical = brain.memory_decoder().unwrap().decoder_synapse_start() as usize;
    for raw in 0..FAMILIES as u8 {
        let counts = lane_counts(&brain, CandidateActionFamily::try_from_raw(raw).unwrap()).unwrap();
        let family_start = usize::from(raw) * ROWS;
        let first = upload.decoder_weight_indices.len() + family_start;
        let lanes = counts.into_iter().enumerate().flat_map(|(lane, count)| std::iter::repeat_n(lane, count));
        for (i, lane) in lanes.enumerate() {
            let meta = upload.decoder_eligibility_metadata[first + i];
            assert_eq!(meta.decoder_head, DecoderHeadKind::MemoryContext.raw());
            assert_eq!(meta.family, u32::from(raw));
            assert_eq!(meta.input_lane, 24 + lane as u32);
            assert_eq!(meta.eligibility_local_index as usize, first + i);
            assert_eq!(meta.global_synapse_id as usize, upload.source_indices.len() + first + i);
            assert_eq!(meta.global_synapse_id, upload.memory_weight_indices[family_start + i]);
            assert_eq!(
                upload.genetic_weights[meta.global_synapse_id as usize].to_bits(),
                brain.synapses()[canonical + family_start + i].genetic_weight().to_bits()
            );
        }
    }
}

fn fixture() -> (Binding, Readback) {
    let mut data = Readback::zeroed();
    data.plan = GpuMemoryChannelPlan {
        schema_version: 1,
        target_latent_lane_start: 24,
        family_value_lane_start: 32,
        decoder_input_stride: 36,
        max_candidate_gain: 0.5,
        memory_decoder_synapse_count: (ROWS * FAMILIES) as u32,
        reserved: [0; 2],
    };
    data.learning.schema_version = u32::from(alife_core::SchemaVersions::CURRENT.learning.raw());
    data.learning.active_weight_bank = 1;
    data.learning.active_weight_generation_lo = 2;
    data.learning.active_weight_generation_hi = 1;
    data.learning.pending_valid = 1;
    data.map = std::array::from_fn(|i| 26000 + i as u32);
    let mut lane_counts = [1; 12];
    lane_counts[0] += ROWS - 12;
    data.inputs[0] = 1.0;
    data.genetic[0] = 0.375;
    data.inputs[8] = 1.0;
    let i = ROWS - 4;
    data.genetic[i] = 0.125;
    data.lifetime[i] = 0.25;
    data.alpha[i] = 0.5;
    data.fast[i] = -0.25;
    data.active[i] = -0.125;
    data.staged[i] = 0.875;
    let binding = Binding {
        original: 0,
        candidate: data.candidate,
        plan: data.plan,
        first: data.map[0],
        request: GpuSelectorMemoryRequest {
            frame_digest: PerceptionFrameDigest([1; 4]),
            candidate_index: 0,
            weighted_family_before: [-0.5, 0.0, 0.0, 0.0],
            weighted_family_after: [1.0, 0.0, 0.0, 0.0],
        },
        lane_counts,
        weight_bank: 1,
        eligibility_bank: 0,
        dispatch_generation: 1,
        weight_generation: (1 << 32) + 2,
    };
    (binding, data)
}

#[test]
fn same_state_keeps_target_lanes_and_clamps_each_full_sum() {
    let (mut binding, data) = fixture();
    let (estimate, traces) = binding.project(&data).unwrap();
    assert_eq!((estimate.raw_before, estimate.raw_after), (0.25, 0.625));
    assert_eq!((estimate.clamped_before, estimate.clamped_after, estimate.clamped_delta), (0.25, 0.5, 0.25));
    assert_eq!(traces.rows, [1; 4]);
    assert_eq!(traces.active_nonzero, [1, 0, 0, 0]);
    assert_eq!(traces.staged_nonzero, [1, 0, 0, 0]);
    assert_eq!(traces.staged_different, [1, 0, 0, 0]);
    binding.request.weighted_family_before[0] = 0.75;
    let (saturated, _) = binding.project(&data).unwrap();
    assert_ne!(saturated.raw_before, saturated.raw_after);
    assert_eq!(saturated.clamped_delta, 0.0);
}

#[test]
fn invalid_binding_or_bank_is_missing_evidence() {
    let (binding, data) = fixture();
    for corrupt in [
        (|d: &mut Readback| d.candidate.candidate_index += 1) as fn(&mut Readback),
        |d| d.candidate.feature_offset += 1,
        |d| d.learning.schema_version ^= 1,
        |d| d.learning.active_weight_bank ^= 1,
        |d| d.learning.active_weight_generation_hi ^= 1,
        |d| d.learning.active_eligibility_bank ^= 1,
        |d| d.learning.pending_valid = 0,
        |d| d.plan.max_candidate_gain = 0.0,
        |d| d.map.swap(0, 1),
        |d| d.inputs[10] = f32::NAN,
        |d| d.fast[7] = f32::INFINITY,
        |d| d.staged[ROWS - 1] = 1.5,
    ] {
        let mut invalid = data;
        corrupt(&mut invalid);
        assert!(binding.project(&invalid).is_none());
    }
    assert_eq!(span(6, &(10..20), 8, 2), Some((6, 18..20)));
    assert!(span(6, &(10..20), 8, 3).is_none());
    assert!(span(6, &(1..u32::MAX), u32::MAX, 1).is_none());
    assert!(span(6, &(0..u32::MAX), u32::MAX, 1).is_none());
}
