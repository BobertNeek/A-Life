//! Check the claimed embedding independently of construction order. A total,
//! in-range permutation is insufficient if it swaps two learned addresses.
use super::*;

impl PhenotypeGrowthReceipt {
    pub fn validate_embedding(
        &self,
        source: &BrainPhenotype,
        target: &BrainPhenotype,
    ) -> Result<(), ScaffoldContractError> {
        let neurons = &self.source_to_target_neurons;
        let synapses = &self.source_to_target_synapses;
        if source.brain_class_id() != BrainCapacityClass::N2048_ID
            || source.lobe_layout() != &N2048FoundationLayoutV1::lobe_layout()
            || target.brain_class_id() != BrainCapacityClass::N4096_RESEARCH_ID
            || target.lobe_layout() != &N4096ResearchLayoutV1::lobe_layout()?
            || self.promoted
            || self.source_hash != source.phenotype_hash()
            || self.target_hash != target.phenotype_hash()
            || self.source_address_map_digest != source.persistent_address_map().digest()
            || self.target_address_map_digest != target.persistent_address_map().digest()
            || !self.language_codebook_preserved
            || source.language_codebook() != target.language_codebook()
            || source.sensor_profile() != target.sensor_profile()
            || source.microstep_count() != target.microstep_count()
            || source.plasticity_receptors() != target.plasticity_receptors()
            || source.sleep_consolidation_plan() != target.sleep_consolidation_plan()
            || source.persistent_address_map().projections() != target.persistent_address_map().projections()
            || *neurons != N4096ResearchLayoutV1::neuron_anchors()
            || synapses.len() != source.synapses().len()
            || self.expansion_neurons_dormant != 2048
            || self.expansion_synapses_dormant != 32768
            || target.synapses().len() != synapses.len() + self.expansion_synapses_dormant as usize
        {
            return Err(compile_error());
        }

        let a = source.cognitive_architecture();
        let b = target.cognitive_architecture();
        let wiring = a
            .inherited_wiring()
            .map(|w| {
                N4096ResearchLayoutV1::transport_wiring(
                    neurons,
                    &w.dendritic_branches,
                    w.vnext_config,
                    &w.vnext_sparse_edges,
                )
            })
            .transpose()?;
        if a.parameters().for_n4096_growth()? != b.parameters()
            || a.allocation() != b.allocation()
            || wiring.as_ref() != b.inherited_wiring()
            || source.sensor_encoder().assignments().len() != target.sensor_encoder().assignments().len()
            || target.plasticity_receptors().first().is_none_or(|r| r.is_delta_enabled())
            || crate::NeuralReceptorPhenotype::compile(source)? != crate::NeuralReceptorPhenotype::compile(target)?
        {
            return Err(compile_error());
        }
        for (x, y) in source.sensor_encoder().assignments().iter().zip(target.sensor_encoder().assignments()) {
            if x.source_group() != y.source_group()
                || x.source_index() != y.source_index()
                || neurons[x.target_neuron() as usize] != y.target_neuron()
                || x.scale().to_bits() != y.scale().to_bits()
                || x.bias().to_bits() != y.bias().to_bits()
                || x.clamp_range() != y.clamp_range()
            {
                return Err(compile_error());
            }
        }
        let mut anchored = vec![false; target.neuron_count() as usize];
        for (old, &new) in neurons.iter().enumerate() {
            anchored[new as usize] = true;
            if source.neuron_dynamics()[old] != target.neuron_dynamics()[new as usize] {
                return Err(compile_error());
            }
        }
        let silent = NeuronDynamics::new(0.0, 0.0, ActivationFunction::Tanh, 1.0, 0.0, 0.0);
        if target.neuron_dynamics().iter().enumerate().any(|(i, row)| !anchored[i] && *row != silent)
            || target.sensor_encoder().assignments().iter().any(|row| !anchored[row.target_neuron() as usize])
        {
            return Err(compile_error());
        }
        let mut seen = vec![false; target.synapses().len()];
        let target_addresses = target.persistent_address_map().synapses();
        let old_expression = crate::phenotype::RecurrentExpression::for_brain(source);
        let new_expression = crate::phenotype::RecurrentExpression::for_brain(target);
        for entry in source.persistent_address_map().synapses() {
            let old = entry.packed_index() as usize;
            let new = synapses[old] as usize;
            let position = target_addresses
                .binary_search_by_key(&entry.address(), |e| e.address())
                .map_err(|_| compile_error())?;
            if target_addresses[position].packed_index() as usize != new || std::mem::replace(&mut seen[new], true) {
                return Err(compile_error());
            }
            let a = &source.synapses()[old];
            let b = &target.synapses()[new];
            if neurons[a.source() as usize] != b.source()
                || neurons[a.target() as usize] != b.target()
                || a.genetic_weight().to_bits() != b.genetic_weight().to_bits()
                || a.alpha().to_bits() != b.alpha().to_bits()
                || a.receptor_index() != b.receptor_index()
                || a.kind() != b.kind()
                || a.route_index() != b.route_index()
                || old_expression.withdrawn(old) != new_expression.withdrawn(new)
            {
                return Err(compile_error());
            }
        }
        for (i, row) in target.synapses().iter().enumerate().filter(|(i, _)| !seen[*i]) {
            if anchored[row.source() as usize]
                || (matches!(row.kind(), CompiledSynapseKind::Recurrent) && anchored[row.target() as usize])
                || row.genetic_weight().to_bits() != 0
                || row.alpha().to_bits() != 0
                || row.receptor_index() != 0
                || new_expression.withdrawn(i)
            {
                return Err(compile_error());
            }
        }
        let old = source.replay_capture_plan();
        let new = target.replay_capture_plan();
        if old.event_capacity() != new.event_capacity()
            || old.sample_capacity() != new.sample_capacity()
            || old.samples_per_event() != new.samples_per_event()
            || old
                .global_synapse_ids()
                .iter()
                .map(|&i| synapses[i as usize])
                .ne(new.global_synapse_ids().iter().copied())
        {
            return Err(compile_error());
        }
        Ok(())
    }
}
