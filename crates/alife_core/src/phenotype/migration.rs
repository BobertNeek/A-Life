//! Research-gated function-preserving N2048 to N4096 phenotype growth.

#[cfg(test)]
mod tests;
mod validation;

use std::collections::BTreeSet;

use crate::{
    ActivationFunction, CandidateActionFamily, LobeKind, LobeLayout, N2048FoundationLayoutV1, ScaffoldContractError,
    CANDIDATE_FEATURE_COUNT,
};

use super::learning::compute_plasticity_plan_digest;
use super::{
    AuxiliaryDecoderPlan, BrainCapacityClass, BrainPhenotype, CandidateDecoderFamilyPlan, CandidateDecoderPlan,
    CompiledBudgets, CompiledProjection, CompiledSynapse, CompiledSynapseKind, DecoderHeadKind,
    DecoderSynapseCoordinate, GlobalPhenotypeBudgetReceipt, NeuronDynamics, PhenotypeCompilerInputs, ReplayCapturePlan,
    RouteBudgetReceipt, SensorEncoderAssignment, SensorEncoderPlan,
};

/// Frozen research layout, outside the production-class registry.
pub struct N4096ResearchLayoutV1;

impl N4096ResearchLayoutV1 {
    pub const NEURON_COUNT: u32 = 4_096;
    pub const RECURRENT_SYNAPSE_COUNT: u32 = 49_152;
    pub const ACTION_DECODER_SYNAPSE_COUNT: u32 = 8_192;
    pub const CANDIDATE_DECODER_SYNAPSE_COUNT: u32 = 7_168;
    // One recurrent 32 x 32 motor bank emits up to six tokens. The codebook,
    // step count and motor offsets are independent of the lobe's reserve.
    pub const SPEECH_DECODER_SYNAPSE_COUNT: u32 =
        crate::SpeechDecoderLayoutV1::INPUT_WIDTH as u32 * crate::SpeechDecoderLayoutV1::OUTPUT_WIDTH as u32;
    pub const MEMORY_DECODER_SYNAPSE_COUNT: u32 = 8_192;

    pub fn lobe_layout() -> Result<LobeLayout, ScaffoldContractError> {
        let mut layout = N2048FoundationLayoutV1::lobe_layout();
        for region in &mut layout.regions {
            region.start *= 2;
            region.len *= 2;
        }
        layout.validate_for_neuron_count(Self::NEURON_COUNT)?;
        Ok(layout)
    }
    /// Canonical packed N2048 ID to the same (lobe, ordinal) in the lower
    /// half. Used to check untrusted receipts and translate legacy defaults.
    pub fn neuron_anchors() -> Vec<u32> {
        let mut anchors = vec![u32::MAX; N2048FoundationLayoutV1::NEURON_COUNT as usize];
        for region in N2048FoundationLayoutV1::lobe_layout().iter_regions() {
            for old in region.start..region.end() {
                anchors[old as usize] = region.start + old;
            }
        }
        anchors
    }

    /// The expressed checkpoint and the inherited template are independent
    /// copies. Transport both with the same address contract. A disabled gate
    /// still has an identity and must be valid before it can be remapped.
    pub fn transport_wiring(
        anchors: &[u32],
        branches: &crate::DendriticBranchSet,
        config: crate::VNextNeuralConfig,
        edges: &[crate::dendritic::SparseNeuralEdge],
    ) -> Result<crate::dendritic::InheritedNeuralWiring, ScaffoldContractError> {
        let invalid = || ScaffoldContractError::InvalidSparseProjectionSchema;
        if anchors != Self::neuron_anchors() {
            return Err(invalid());
        }
        let n = N2048FoundationLayoutV1::NEURON_COUNT;
        branches.validate_for_neuron_count(n)?;
        config.validate_for_neuron_count(n)?;
        crate::dendritic::validate_sparse_edges(n, edges)?;
        let gate = |id: u32| anchors.get(id as usize).copied().ok_or_else(invalid);
        let vnext_config = crate::VNextNeuralConfig {
            kv_write_gate_neuron: gate(config.kv_write_gate_neuron)?,
            kv_reset_gate_neuron: gate(config.kv_reset_gate_neuron)?,
            ..config
        };
        let map = |id: u32| anchors[id as usize];
        let mut rows = branches.branches().to_vec();
        for row in &mut rows {
            row.target = map(row.target);
            for tap in &mut row.inputs {
                tap.source = map(tap.source);
            }
        }
        let wiring = crate::dendritic::InheritedNeuralWiring {
            dendritic_branches: crate::DendriticBranchSet::new_for_neuron_count(Self::NEURON_COUNT, rows)?,
            vnext_config,
            vnext_sparse_edges: edges
                .iter()
                .map(|edge| crate::dendritic::SparseNeuralEdge {
                    source: map(edge.source),
                    target: map(edge.target),
                    ..*edge
                })
                .collect(),
        };
        wiring.validate(
            BrainCapacityClass::N4096_RESEARCH_ID,
            crate::dendritic::max_dendritic_branches(Self::NEURON_COUNT) as u16,
        )?;
        Ok(wiring)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PhenotypeGrowthReceipt {
    pub source_hash: super::PhenotypeHash,
    pub target_hash: super::PhenotypeHash,
    pub source_address_map_digest: crate::Blake3Digest,
    pub target_address_map_digest: crate::Blake3Digest,
    pub source_to_target_neurons: Vec<u32>,
    pub source_to_target_synapses: Vec<u32>,
    pub expansion_neurons_dormant: u32,
    pub expansion_synapses_dormant: u32,
    pub language_codebook_preserved: bool,
    pub promoted: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PhenotypeGrowthMigration {
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub phenotype: BrainPhenotype,
    pub receipt: PhenotypeGrowthReceipt,
}

impl PhenotypeGrowthMigration {
    pub fn compile_n2048_to_n4096(
        source: &BrainPhenotype,
        source_inputs: &PhenotypeCompilerInputs,
    ) -> Result<Self, ScaffoldContractError> {
        let source_capacity = BrainCapacityClass::n2048();
        source_inputs.validate_against(&source_capacity)?;
        source.validate_against(&source_capacity)?;
        if source.compiler_inputs_digest() != source_inputs.canonical_digest()
            || source.lobe_layout() != &N2048FoundationLayoutV1::lobe_layout()
            || source.neuron_count() != N2048FoundationLayoutV1::NEURON_COUNT
            || source.projections().len() != N2048FoundationLayoutV1::route_specs().len() + 2
            || source.foundation_abi().n2048_experimental_graph().is_some()
            || source.cognitive_channel_plan().is_some()
            || !matches!(source.cognitive_architecture().schema_version(), 1..=5)
            || &super::PhenotypeCompiler::compile_validated(source_inputs, &source_capacity)? != source
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let target_capacity = BrainCapacityClass::n4096_research();
        let target_layout = N4096ResearchLayoutV1::lobe_layout()?;
        // Persistent-address entries are ordered canonically by address, not
        // by packed neuron index. Build the receipt as an actual packed-index
        // lookup table so physical lobe order cannot silently rebind neurons.
        let mut source_to_target_neurons = vec![u32::MAX; source.neuron_count() as usize];
        for entry in source.persistent_address_map().neurons() {
            let source_index = entry.packed_index() as usize;
            let target_index =
                packed_neuron_for_address(&target_layout, entry.address().lobe, entry.address().ordinal)?;
            let mapped = source_to_target_neurons.get_mut(source_index).ok_or_else(compile_error)?;
            if *mapped != u32::MAX {
                return Err(compile_error());
            }
            *mapped = target_index;
        }
        if source_to_target_neurons != N4096ResearchLayoutV1::neuron_anchors() {
            return Err(compile_error());
        }

        // Preserve the expressed genes, including bound, motor layout, grip,
        // regional allocation and plasticity. Only the class identity and the
        // packed addresses change. Never attach an N2048 asset to a new ABI.
        let mut target_genome = source_inputs.genome().clone();
        target_genome.brain_class_id = target_capacity.id();
        target_genome.id = crate::GenomeId(
            crate::GenomeSeedSet::from_species_seed(target_genome.species_seed, target_capacity.id()).genome_id_seed,
        );
        target_genome.parent_genome_ids = vec![source_inputs.genome().id];
        for milestone in &mut target_genome.developmental_schedule.milestones {
            if milestone.target_brain_class_id == Some(source_capacity.id()) {
                milestone.target_brain_class_id = Some(target_capacity.id());
            }
        }
        for row in &mut target_genome.alpha_mask.per_synapse_overrides {
            for neuron in [&mut row.synapse.source, &mut row.synapse.target] {
                neuron.0 = *source_to_target_neurons.get(neuron.0 as usize).ok_or_else(compile_error)?;
            }
        }
        if let Some(wiring) = &target_genome.inherited_wiring {
            target_genome.inherited_wiring = Some(
                N4096ResearchLayoutV1::transport_wiring(
                    &source_to_target_neurons,
                    &wiring.dendritic_branches,
                    wiring.vnext_config,
                    &wiring.vnext_sparse_edges,
                )?
                .into(),
            );
        }
        let architecture = source_inputs.genome().cognitive_architecture().for_n4096_growth()?;
        target_genome = target_genome.with_cognitive_architecture(architecture)?;
        let mut target_development = source_inputs.development().clone();
        target_development.genome_id = target_genome.id;
        let target_inputs = PhenotypeCompilerInputs::try_new(
            target_genome,
            &target_capacity,
            target_development,
            source.sensor_profile(),
        )?;
        let mut source_to_target_synapses = vec![u32::MAX; source.synapses().len()];
        let mut projections = Vec::with_capacity(source.projections().len());
        let mut synapses = Vec::with_capacity(65_536);
        let mut receipts = Vec::with_capacity(source.projections().len());
        let recurrent_route_count = crate::N2048FoundationLayoutV1::route_specs().len();
        for projection in source.projections().iter().take(recurrent_route_count) {
            let route = projection.route_index();
            let start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
            let (source_start, source_len) = projection.synapse_range();
            let source_slice = &source.synapses()[source_start as usize..(source_start + source_len) as usize];
            let source_lobe_len = source.lobe_layout().region(projection.source_lobe()).ok_or_else(compile_error)?.len;
            let target_lobe_len = source.lobe_layout().region(projection.target_lobe()).ok_or_else(compile_error)?.len;
            let mut rows = Vec::with_capacity(source_slice.len() * 2);
            for (local, old) in source_slice.iter().enumerate() {
                let mapped = remap_synapse(old, source.lobe_layout(), &target_layout, route)?;
                rows.push((Some(source_start + local as u32), mapped));
                let mut dormant = CompiledSynapse::new(
                    offset_packed_neuron(old.source(), source.lobe_layout(), &target_layout, source_lobe_len)?,
                    offset_packed_neuron(old.target(), source.lobe_layout(), &target_layout, target_lobe_len)?,
                    0.0,
                    0.0,
                    route,
                    CompiledSynapseKind::Recurrent,
                );
                dormant.set_receptor_index(0);
                rows.push((None, dormant));
            }
            rows.sort_by_key(|(_, row)| (row.source(), row.target()));
            for (old_index, row) in rows {
                let new_index = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
                if let Some(old_index) = old_index {
                    source_to_target_synapses[old_index as usize] = new_index;
                }
                synapses.push(row);
            }
            let len = u32::try_from(synapses.len()).map_err(|_| compile_error())? - start;
            let active_tiles = active_tile_count(&synapses[start as usize..(start + len) as usize]);
            projections.push(CompiledProjection::new(
                route,
                projection.source_lobe(),
                projection.target_lobe(),
                projection.projection_type(),
                projection.active_tile_policy(),
                projection.update_cadence(),
                projection.priority(),
                projection.delay_microsteps(),
                start,
                len,
                active_tiles,
            ));
            receipts.push(route_receipt(route, active_tiles, len, 0, 0));
        }
        let action_projection = source.projections().get(recurrent_route_count).ok_or_else(compile_error)?;
        let action_route = action_projection.route_index();
        let action_start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
        let target_motor = target_layout.region(LobeKind::ActionPlanning).ok_or_else(compile_error)?;
        let old_motor_len = source.lobe_layout().region(LobeKind::ActionPlanning).ok_or_else(compile_error)?.len;
        let mut families = Vec::with_capacity(8);
        for raw in 0_u8..8 {
            let family = CandidateActionFamily::try_from_raw(raw)?;
            let source_family = source
                .candidate_decoder()
                .families()
                .iter()
                .find(|plan| plan.family() == family)
                .ok_or_else(compile_error)?;
            let family_start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
            let mut rows = Vec::with_capacity(896);
            for (old_index, old) in source.synapses().iter().enumerate() {
                let CompiledSynapseKind::Decoder(coordinate) = old.kind() else {
                    continue;
                };
                if coordinate.head() == DecoderHeadKind::ActionCandidate && coordinate.family() == family {
                    rows.push((
                        Some(u32::try_from(old_index).map_err(|_| compile_error())?),
                        remap_synapse(old, source.lobe_layout(), &target_layout, action_route)?,
                    ));
                }
            }
            let mut added = 0_u32;
            'lanes: for input_lane in 0_u16..CANDIDATE_FEATURE_COUNT as u16 {
                for motor_index in old_motor_len as u16..target_motor.len as u16 {
                    let neuron = target_motor.start + u32::from(motor_index);
                    let mut row = CompiledSynapse::new(
                        neuron,
                        neuron,
                        0.0,
                        0.0,
                        action_route,
                        CompiledSynapseKind::Decoder(DecoderSynapseCoordinate::new(
                            DecoderHeadKind::ActionCandidate,
                            family,
                            input_lane,
                            motor_index,
                        )),
                    );
                    row.set_receptor_index(0);
                    rows.push((None, row));
                    added += 1;
                    if added == 512 {
                        break 'lanes;
                    }
                }
            }
            rows.sort_by_key(|(_, row)| match row.kind() {
                CompiledSynapseKind::Decoder(coordinate) => {
                    (coordinate.input_lane(), coordinate.motor_index(), row.source(), row.target())
                }
                CompiledSynapseKind::Recurrent => unreachable!(),
            });
            for (old_index, row) in rows {
                let new_index = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
                if let Some(old_index) = old_index {
                    source_to_target_synapses[old_index as usize] = new_index;
                }
                synapses.push(row);
            }
            families.push(
                CandidateDecoderFamilyPlan::new(
                    family,
                    source_family.bias(),
                    family_start,
                    u32::try_from(synapses.len()).map_err(|_| compile_error())? - family_start,
                )
                .with_innate_priority(
                    source_family.innate_drive_mask(),
                    source_family.innate_gain(),
                    source_family.innate_cue_lane(),
                    source_family.innate_cue_inverted(),
                    source_family.innate_requires_reach(),
                ),
            );
        }
        let memory_channel = super::io_compile::memory_channel_for_genome(
            target_inputs.genome(),
            N4096ResearchLayoutV1::MEMORY_DECODER_SYNAPSE_COUNT,
        )?;
        let candidate = CandidateDecoderPlan::try_new(
            target_motor.start,
            u16::try_from(target_motor.len).map_err(|_| compile_error())?,
            CANDIDATE_FEATURE_COUNT as u16,
            u16::try_from(memory_channel.decoder_input_stride()).map_err(|_| compile_error())?,
            Some(memory_channel),
            families,
        )?;
        let speech_start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
        for (old_index, old) in source.synapses().iter().enumerate() {
            if matches!(
                old.kind(),
                CompiledSynapseKind::Decoder(coordinate)
                    if coordinate.head() == DecoderHeadKind::SpeechPayload
            ) {
                let new_index = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
                source_to_target_synapses[old_index] = new_index;
                synapses.push(remap_synapse(old, source.lobe_layout(), &target_layout, action_route)?);
            }
        }
        let speech = AuxiliaryDecoderPlan::try_new(
            DecoderHeadKind::SpeechPayload,
            crate::SpeechDecoderLayoutV1::INPUT_WIDTH,
            crate::SpeechDecoderLayoutV1::OUTPUT_WIDTH,
            speech_start,
            N4096ResearchLayoutV1::SPEECH_DECODER_SYNAPSE_COUNT,
        )?;
        let action_len = u32::try_from(synapses.len()).map_err(|_| compile_error())? - action_start;
        projections.push(CompiledProjection::new(
            action_route,
            action_projection.source_lobe(),
            action_projection.target_lobe(),
            action_projection.projection_type(),
            action_projection.active_tile_policy(),
            action_projection.update_cadence(),
            action_projection.priority(),
            0,
            action_start,
            action_len,
            0,
        ));
        receipts.push(route_receipt(action_route, 0, 0, action_len, 0));
        let memory_projection = source
            .projections()
            .get(recurrent_route_count.checked_add(1).ok_or_else(compile_error)?)
            .ok_or_else(compile_error)?;
        let memory_route = memory_projection.route_index();
        let memory_start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
        let source_episodic_len = source.lobe_layout().region(LobeKind::MemoryInterface).ok_or_else(compile_error)?.len;
        let mut memory_rows = Vec::with_capacity(8_192);
        for (old_index, old) in source.synapses().iter().enumerate() {
            let CompiledSynapseKind::Decoder(coordinate) = old.kind() else {
                continue;
            };
            if coordinate.head() != DecoderHeadKind::MemoryContext {
                continue;
            }
            memory_rows.push((
                Some(u32::try_from(old_index).map_err(|_| compile_error())?),
                remap_synapse(old, source.lobe_layout(), &target_layout, memory_route)?,
            ));
            let mut dormant = CompiledSynapse::new(
                offset_packed_neuron(old.source(), source.lobe_layout(), &target_layout, source_episodic_len)?,
                remap_packed_neuron(old.target(), source.lobe_layout(), &target_layout)?,
                0.0,
                0.0,
                memory_route,
                old.kind(),
            );
            dormant.set_receptor_index(0);
            memory_rows.push((None, dormant));
        }
        memory_rows.sort_by_key(|(_, row)| match row.kind() {
            CompiledSynapseKind::Decoder(coordinate) => (
                coordinate.family().raw(),
                coordinate.input_lane(),
                coordinate.motor_index(),
                row.source(),
                row.target(),
            ),
            CompiledSynapseKind::Recurrent => unreachable!(),
        });
        for (old_index, row) in memory_rows {
            let new_index = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
            if let Some(old_index) = old_index {
                source_to_target_synapses[old_index as usize] = new_index;
            }
            synapses.push(row);
        }
        let memory_len = u32::try_from(synapses.len()).map_err(|_| compile_error())? - memory_start;
        let memory = AuxiliaryDecoderPlan::try_new(DecoderHeadKind::MemoryContext, 128, 64, memory_start, memory_len)?;
        projections.push(CompiledProjection::new(
            memory_route,
            memory_projection.source_lobe(),
            memory_projection.target_lobe(),
            memory_projection.projection_type(),
            memory_projection.active_tile_policy(),
            memory_projection.update_cadence(),
            memory_projection.priority(),
            0,
            memory_start,
            memory_len,
            0,
        ));
        receipts.push(route_receipt(memory_route, 0, 0, 0, memory_len));
        if source_to_target_synapses.contains(&u32::MAX) {
            return Err(compile_error());
        }
        let sensor_encoder = SensorEncoderPlan::try_new(
            source.sensor_profile(),
            source
                .sensor_encoder()
                .assignments()
                .iter()
                .map(|assignment| {
                    let (min, max) = assignment.clamp_range();
                    Ok(SensorEncoderAssignment::new(
                        assignment.source_group(),
                        assignment.source_index(),
                        remap_packed_neuron(assignment.target_neuron(), source.lobe_layout(), &target_layout)?,
                        assignment.scale(),
                        assignment.bias(),
                        min,
                        max,
                    ))
                })
                .collect::<Result<Vec<_>, ScaffoldContractError>>()?,
        )?;
        let dynamics = compile_dynamics(source, &target_layout)?;
        let replay_ids = source
            .replay_capture_plan()
            .global_synapse_ids()
            .iter()
            .map(|id| source_to_target_synapses[*id as usize])
            .collect::<Vec<_>>();
        let replay = ReplayCapturePlan::try_new(
            replay_ids,
            source.replay_capture_plan().samples_per_event(),
            source.replay_capture_plan().event_capacity(),
            source.replay_capture_plan().sample_capacity(),
        )?;
        let plasticity_digest =
            compute_plasticity_plan_digest(source.plasticity_receptors(), &replay, source.sleep_consolidation_plan())?;
        let active_tiles = receipts.iter().map(|row| row.active_tiles).sum();
        let budgets = CompiledBudgets {
            capacity_class_id: target_capacity.id(),
            execution_abi_digest: target_capacity.canonical_digest(),
            routes: receipts,
            global: GlobalPhenotypeBudgetReceipt {
                neuron_count: N4096ResearchLayoutV1::NEURON_COUNT,
                active_tiles,
                recurrent_synapses: N4096ResearchLayoutV1::RECURRENT_SYNAPSE_COUNT,
                action_decoder_synapses: N4096ResearchLayoutV1::ACTION_DECODER_SYNAPSE_COUNT,
                memory_decoder_synapses: N4096ResearchLayoutV1::MEMORY_DECODER_SYNAPSE_COUNT,
                total_synapses: 65_536,
                immutable_payload_words: 65_536,
                candidate_capacity: target_capacity.execution().max_candidates(),
                object_slot_capacity: target_capacity.execution().max_object_slots(),
                memory_context_capacity: target_capacity.execution().max_memory_context_records(),
                decoder_input_lanes: candidate.flattened_input_lane_count(),
                replay_event_capacity: replay.event_capacity(),
                replay_eligibility_sample_capacity: replay.sample_capacity(),
                replay_capture_synapse_count: replay.global_synapse_ids().len() as u32,
            },
        };
        let phenotype = BrainPhenotype::try_new(
            &target_inputs,
            &target_capacity,
            N4096ResearchLayoutV1::NEURON_COUNT,
            source.microstep_count(),
            target_layout,
            projections,
            synapses,
            dynamics,
            sensor_encoder,
            candidate,
            Some(speech),
            Some(memory),
            source.plasticity_receptors().to_vec(),
            replay,
            *source.sleep_consolidation_plan(),
            plasticity_digest,
            budgets,
            Some((source, source_inputs)),
        )?;
        if source.language_codebook() != phenotype.language_codebook() {
            return Err(compile_error());
        }
        let receipt = PhenotypeGrowthReceipt {
            source_hash: source.phenotype_hash(),
            target_hash: phenotype.phenotype_hash(),
            source_address_map_digest: source.persistent_address_map().digest(),
            target_address_map_digest: phenotype.persistent_address_map().digest(),
            source_to_target_neurons,
            source_to_target_synapses,
            expansion_neurons_dormant: 2_048,
            expansion_synapses_dormant: 32_768,
            language_codebook_preserved: source.language_codebook() == phenotype.language_codebook(),
            promoted: false,
        };
        receipt.validate_embedding(source, &phenotype)?;
        Ok(Self { compiler_inputs: target_inputs, phenotype, receipt })
    }
}

fn remap_synapse(
    old: &CompiledSynapse,
    source_layout: &LobeLayout,
    target_layout: &LobeLayout,
    route: u16,
) -> Result<CompiledSynapse, ScaffoldContractError> {
    let mut row = CompiledSynapse::new(
        remap_packed_neuron(old.source(), source_layout, target_layout)?,
        remap_packed_neuron(old.target(), source_layout, target_layout)?,
        old.genetic_weight(),
        old.alpha(),
        route,
        old.kind(),
    );
    row.set_receptor_index(old.receptor_index());
    Ok(row)
}

pub(super) fn remap_packed_neuron(
    packed: u32,
    source_layout: &LobeLayout,
    target_layout: &LobeLayout,
) -> Result<u32, ScaffoldContractError> {
    let source_region = source_layout.lobe_by_neuron_index(packed).ok_or_else(compile_error)?;
    packed_neuron_for_address(target_layout, source_region.kind, packed - source_region.start)
}

fn offset_packed_neuron(
    packed: u32,
    source_layout: &LobeLayout,
    target_layout: &LobeLayout,
    ordinal_offset: u32,
) -> Result<u32, ScaffoldContractError> {
    let source_region = source_layout.lobe_by_neuron_index(packed).ok_or_else(compile_error)?;
    packed_neuron_for_address(target_layout, source_region.kind, packed - source_region.start + ordinal_offset)
}

fn packed_neuron_for_address(layout: &LobeLayout, lobe: LobeKind, ordinal: u32) -> Result<u32, ScaffoldContractError> {
    let region = layout.region(lobe).filter(|region| ordinal < region.len).ok_or_else(compile_error)?;
    Ok(region.start + ordinal)
}

fn active_tile_count(rows: &[CompiledSynapse]) -> u32 {
    rows.iter().map(|row| (row.source() / 16, row.target() / 16)).collect::<BTreeSet<_>>().len() as u32
}

fn route_receipt(route_index: u16, active_tiles: u32, recurrent: u32, action: u32, memory: u32) -> RouteBudgetReceipt {
    let total = recurrent + action + memory;
    RouteBudgetReceipt {
        route_index,
        active_tiles,
        recurrent_synapses: recurrent,
        action_decoder_synapses: action,
        memory_decoder_synapses: memory,
        immutable_payload_words: total,
        tile_ceiling: active_tiles,
        synapse_ceiling: total,
        payload_word_ceiling: total,
    }
}

fn compile_dynamics(
    source: &BrainPhenotype,
    target_layout: &LobeLayout,
) -> Result<Vec<NeuronDynamics>, ScaffoldContractError> {
    let mut rows = Vec::with_capacity(N4096ResearchLayoutV1::NEURON_COUNT as usize);
    for target in 0..N4096ResearchLayoutV1::NEURON_COUNT {
        let region = target_layout.lobe_by_neuron_index(target).ok_or_else(compile_error)?;
        let ordinal = target - region.start;
        let source_region = source.lobe_layout().region(region.kind).ok_or_else(compile_error)?;
        if ordinal < source_region.len {
            rows.push(source.neuron_dynamics()[(source_region.start + ordinal) as usize]);
        } else {
            // Zero update gain keeps a zero opening state silent even under
            // a nonzero global receptor threshold shift.
            rows.push(NeuronDynamics::new(0.0, 0.0, ActivationFunction::Tanh, 1.0, 0.0, 0.0));
        }
    }
    Ok(rows)
}

const fn compile_error() -> ScaffoldContractError {
    ScaffoldContractError::PhenotypeCompile
}
