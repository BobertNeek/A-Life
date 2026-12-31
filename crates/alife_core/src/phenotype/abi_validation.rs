//! Validation helpers for frozen route and decoder ABI partitions.

use crate::{Blake3Digest, BrainCapacityClass, ContractError::PhenotypeCompile};

use super::{
    BrainPhenotype, CompiledProjection, CompiledSynapse, CompiledSynapseKind, DecoderHeadKind, DecoderSynapseCoordinate,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProjectionKind {
    Recurrent,
    ActionAndSpeechDecoder,
    MemoryDecoder,
    CognitiveDecoder,
}

pub(super) fn classify_projection(synapses: &[CompiledSynapse]) -> crate::ContractResult<ProjectionKind> {
    let mut kind = None;
    for synapse in synapses {
        let current = match synapse.kind() {
            CompiledSynapseKind::Recurrent => ProjectionKind::Recurrent,
            CompiledSynapseKind::Decoder(coordinate)
                if matches!(coordinate.head(), DecoderHeadKind::ActionCandidate | DecoderHeadKind::SpeechPayload) =>
            {
                ProjectionKind::ActionAndSpeechDecoder
            }
            CompiledSynapseKind::Decoder(coordinate) if coordinate.head() == DecoderHeadKind::CognitiveContext => {
                ProjectionKind::CognitiveDecoder
            }
            CompiledSynapseKind::Decoder(coordinate) if coordinate.head() == DecoderHeadKind::MemoryContext => {
                ProjectionKind::MemoryDecoder
            }
            _ => return Err(PhenotypeCompile),
        };
        bail_if!(kind.is_some_and(|prior| prior != current), PhenotypeCompile);
        kind = Some(current);
    }
    kind.ok_or(PhenotypeCompile)
}

pub(super) fn validate_decoder_synapse(
    phenotype: &BrainPhenotype,
    projection_kind: ProjectionKind,
    synapse: &CompiledSynapse,
    coordinate: DecoderSynapseCoordinate,
) -> crate::ContractResult<()> {
    match coordinate.head() {
        DecoderHeadKind::ActionCandidate => {
            let decoder = phenotype.candidate_decoder();
            let motor_neuron =
                decoder.motor_start().checked_add(u32::from(coordinate.motor_index())).ok_or(PhenotypeCompile)?;
            bail_if!(
                projection_kind != ProjectionKind::ActionAndSpeechDecoder
                    || coordinate.input_lane() >= decoder.flattened_input_lane_count()
                    || coordinate.motor_index() >= decoder.motor_width()
                    || synapse.source() != motor_neuron
                    || synapse.target() != motor_neuron,
                PhenotypeCompile
            );
        }
        DecoderHeadKind::SpeechPayload => {
            let plan = phenotype.speech_decoder().ok_or(PhenotypeCompile)?;
            let motor_start = phenotype.candidate_decoder().motor_start();
            bail_if!(
                projection_kind != ProjectionKind::ActionAndSpeechDecoder
                    || plan.head() != DecoderHeadKind::SpeechPayload
                    || coordinate.family() != crate::CandidateActionFamily::Other
                    || coordinate.input_lane() >= plan.input_width()
                    || coordinate.motor_index() >= plan.output_width()
                    || synapse.source()
                        != motor_start
                            + crate::SpeechDecoderLayoutV1::MOTOR_SOURCE_OFFSET
                            + u32::from(coordinate.input_lane())
                    || synapse.target()
                        != motor_start
                            + crate::SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET
                            + u32::from(coordinate.motor_index()),
                PhenotypeCompile
            );
        }
        DecoderHeadKind::MemoryContext => {
            let plan = phenotype.memory_decoder().ok_or(PhenotypeCompile)?;
            let episodic = phenotype.lobe_layout().region(crate::LobeKind::MemoryInterface).ok_or(PhenotypeCompile)?;
            let core = phenotype.lobe_layout().region(crate::LobeKind::TemporalPredictive).ok_or(PhenotypeCompile)?;
            let channel = phenotype.candidate_decoder().memory_channel().ok_or(PhenotypeCompile)?;
            let source_end = episodic.start.checked_add(episodic.len).ok_or(PhenotypeCompile)?;
            let target_end = core.start.checked_add(core.len).ok_or(PhenotypeCompile)?;
            bail_if!(
                projection_kind != ProjectionKind::MemoryDecoder
                    || plan.head() != DecoderHeadKind::MemoryContext
                    || u32::from(coordinate.input_lane()) < channel.target_latent_lane_start()
                    || u32::from(coordinate.input_lane()) >= channel.decoder_input_stride()
                    || coordinate.motor_index() >= plan.output_width()
                    || coordinate.family().raw()
                        != u8::try_from(coordinate.motor_index() % 8).map_err(|_| PhenotypeCompile)?
                    || synapse.source() < episodic.start
                    || synapse.source() >= source_end
                    || synapse.target() != core.start + u32::from(coordinate.motor_index())
                    || synapse.target() >= target_end,
                PhenotypeCompile
            );
        }
        DecoderHeadKind::CognitiveContext => {
            let plan = phenotype.cognitive_decoder().ok_or(PhenotypeCompile)?;
            let episodic = phenotype.lobe_layout().region(crate::LobeKind::MemoryInterface).ok_or(PhenotypeCompile)?;
            let core = phenotype.lobe_layout().region(crate::LobeKind::TemporalPredictive).ok_or(PhenotypeCompile)?;
            bail_if!(
                projection_kind != ProjectionKind::CognitiveDecoder
                    || plan.head() != DecoderHeadKind::CognitiveContext
                    || coordinate.input_lane() < crate::COGNITIVE_CHANNEL_LANE_START
                    || coordinate.input_lane() >= crate::COGNITIVE_CHANNEL_LANE_END
                    || coordinate.family().raw() >= crate::COGNITIVE_CHANNEL_FAMILY_COUNT
                    || coordinate.motor_index() >= plan.output_width()
                    || coordinate.motor_index() != u16::from(coordinate.family().raw())
                    || synapse.source() < episodic.start
                    || synapse.source() >= episodic.start + episodic.len
                    || synapse.target() != core.start + u32::from(coordinate.family().raw()),
                PhenotypeCompile
            );
        }
    }
    Ok(())
}

pub(super) fn compute_abi_digests(
    capacity: &BrainCapacityClass,
    _selection: &crate::FoundationAbiSelection,
    projections: &[CompiledProjection],
    synapses: &[CompiledSynapse],
) -> (Blake3Digest, Blake3Digest) {
    if capacity.id() == BrainCapacityClass::N2048_ID {
        return (
            crate::N2048FoundationLayoutV1::route_abi_digest(),
            crate::N2048FoundationLayoutV1::plasticity_abi_digest(),
        );
    }
    let recurrent = projections.iter().filter(|projection| {
        let (start, len) = projection.synapse_range();
        synapses[start as usize..(start + len) as usize]
            .iter()
            .all(|synapse| matches!(synapse.kind(), CompiledSynapseKind::Recurrent))
    });
    let route = crate::foundation::procedural_route_digest(
        recurrent
            .clone()
            .map(|projection| (projection.source_lobe(), projection.target_lobe(), projection.synapse_range().1)),
    );
    let plasticity = crate::foundation::procedural_plasticity_digest(recurrent.map(|projection| {
        let (start, len) = projection.synapse_range();
        let alpha_fold = synapses[start as usize..(start + len) as usize]
            .iter()
            .enumerate()
            .fold(0_u32, |fold, (index, synapse)| fold ^ synapse.alpha().to_bits().rotate_left((index % 31) as u32));
        (projection.route_index(), len, alpha_fold)
    }));
    (route, plasticity)
}

pub(super) fn canonical_recurrent_projection(projection: &CompiledProjection) -> bool {
    super::topology_compile::canonical_route(crate::ProjectionKey::new(
        projection.source_lobe(),
        projection.target_lobe(),
    ))
    .is_some_and(|route| {
        projection.projection_type() == route.projection_type
            && projection.update_cadence() == route.update_cadence
            && projection.active_tile_policy() == route.active_tile_policy
            && projection.priority() == route.priority
    })
}
