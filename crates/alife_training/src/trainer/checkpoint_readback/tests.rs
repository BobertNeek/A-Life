use super::*;

fn encode_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn packed_bytes(weights: &[u32], optimizer: &[u32]) -> Vec<u8> {
    let mut bytes = encode_words(weights);
    bytes.extend(encode_words(optimizer));
    bytes
}

fn decoded_words(state: CheckpointReadback) -> Vec<u32> {
    state
        .weights
        .into_iter()
        .chain(state.first_moment)
        .chain(state.second_moment)
        .map(f32::to_bits)
        .chain(state.update_ages)
        .collect()
}

#[test]
fn packed_decode_is_bit_exact_to_three_read_reference_for_all_lanes() {
    let finite = [
        0,
        (-0.0_f32).to_bits(),
        1,
        0x8000_0001,
        1.25_f32.to_bits(),
        (-2.5_f32).to_bits(),
        f32::MAX.to_bits(),
        f32::MIN_POSITIVE.to_bits(),
    ];
    let ages = [0, 1, 7, 0x7fc0_0001, 0xffff_ffff, 0x8000_0000];
    for count in [1, 3, 7, 2048, 32768] {
        let weights: Vec<_> = (0..count).map(|i| finite[i % finite.len()]).collect();
        let mut optimizer: Vec<_> = (0..count * 2)
            .map(|i| finite[(i + 3) % finite.len()])
            .collect();
        optimizer.extend((0..count).map(|i| ages[i % ages.len()]));
        // Independent three-read interpretation: float moments/weights, integer ages.
        let reference: Vec<_> = weights
            .iter()
            .chain(&optimizer[..count * 2])
            .chain(&optimizer[count * 2..])
            .copied()
            .collect();
        let bytes = packed_bytes(&weights, &optimizer);
        let layout = CheckpointReadbackLayout::new(count, bytes.len() as u64).unwrap();
        let state = layout.decode(&bytes).unwrap();
        assert_eq!(state.weights.len(), count);
        assert_eq!(state.first_moment.len(), count);
        assert_eq!(state.second_moment.len(), count);
        assert_eq!(state.update_ages.len(), count);
        let actual = decoded_words(state);
        assert_eq!(actual, reference);
        assert_eq!(encode_words(&actual), bytes);
    }
}

#[test]
fn every_float_lane_rejects_infinities_and_nan_payloads() {
    let layout = CheckpointReadbackLayout::new(3, 48).unwrap();
    for invalid in [0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 0x7f80_0001] {
        for position in 0..9 {
            let mut values = vec![0; 12];
            values[position] = invalid;
            assert!(matches!(
                layout.decode(&encode_words(&values)),
                Err(TrainingError::MalformedReadback)
            ));
        }
        let values = [0, 0, 0, 0, 0, 0, 0, 0, 0, invalid, invalid, invalid];
        assert_eq!(
            layout.decode(&encode_words(&values)).unwrap().update_ages,
            vec![invalid; 3]
        );
    }
}
