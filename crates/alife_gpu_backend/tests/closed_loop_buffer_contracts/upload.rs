use std::collections::BTreeSet;

use alife_core::CompiledSynapseKind;
use alife_gpu_backend::GpuPhenotypeUpload;

use super::support::{production_phenotypes, recurrent_count};

#[test]
fn recurrent_and_decoder_views_are_a_disjoint_complete_global_partition() {
    for phenotype in production_phenotypes() {
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        let recurrent = recurrent_count(&phenotype) as u32;
        let candidate_decoder = phenotype.candidate_decoder().decoder_synapse_count();
        let total = phenotype.synapses().len() as u32;

        assert_eq!(
            upload.target_offsets.len(),
            phenotype.neuron_count() as usize + 1
        );
        assert_eq!(upload.target_offsets[0], 0);
        assert_eq!(*upload.target_offsets.last().unwrap(), recurrent);
        assert!(upload
            .target_offsets
            .windows(2)
            .all(|span| span[0] <= span[1]));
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
        assert_eq!(
            upload.source_indices,
            expected_recurrent
                .iter()
                .map(|row| row.source())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            upload.route_indices,
            expected_recurrent
                .iter()
                .map(|row| u32::from(row.route_index()))
                .collect::<Vec<_>>()
        );

        let recurrent_ids: BTreeSet<u32> = (0..recurrent).collect();
        let candidate_decoder_ids: BTreeSet<u32> = upload
            .decoder_weight_indices
            .iter()
            .map(|row| row.global_synapse_id)
            .collect();
        assert!(recurrent_ids.is_disjoint(&candidate_decoder_ids));
        assert_eq!(candidate_decoder_ids.first().copied(), Some(recurrent));
        assert_eq!(candidate_decoder_ids.len(), candidate_decoder as usize);
        assert_eq!(
            candidate_decoder_ids,
            (recurrent..recurrent + candidate_decoder).collect(),
        );

        let candidate_execution_ids: BTreeSet<u32> = recurrent_ids
            .union(&candidate_decoder_ids)
            .copied()
            .collect();
        assert!(candidate_execution_ids.iter().all(|id| *id < total));
        let auxiliary_ids: BTreeSet<u32> =
            (recurrent + candidate_decoder..total).collect::<BTreeSet<_>>();
        assert!(candidate_execution_ids.is_disjoint(&auxiliary_ids));
        assert_eq!(
            candidate_execution_ids
                .union(&auxiliary_ids)
                .copied()
                .collect::<BTreeSet<_>>(),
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
            assert_eq!(
                upload.genetic_weights[global_id].to_bits(),
                compiled.genetic_weight().to_bits()
            );
            assert_eq!(
                upload.alpha[global_id].to_bits(),
                compiled.alpha().to_bits()
            );
        }
        let expected_candidate_decoders = expected_all_decoders
            .iter()
            .copied()
            .filter(|(_, coordinate)| {
                coordinate.head() == alife_core::DecoderHeadKind::ActionCandidate
            })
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
}

#[test]
fn phenotype_upload_validation_rejects_every_task4_corruption_category() {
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
