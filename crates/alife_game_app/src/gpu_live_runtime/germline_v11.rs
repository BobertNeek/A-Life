//! Germline v11 structural topology helpers for multi-creature cohort evaluation.
//!
//! Copies only germline dendritic branches, vNext config, and vNext sparse edges
//! onto an admitted organism without carrying over any lifetime memories,
//! activations, or KV scratchpad contents.

use super::*;

impl GpuLiveBrainRuntime {
    pub fn apply_germline_v11_topology(
        &mut self,
        organism_id: OrganismId,
        dendritic_branches: alife_core::DendriticBranchSet,
        vnext_config: alife_core::VNextNeuralConfig,
        vnext_sparse_edges: Vec<alife_gpu_backend::GpuV11SparseEdge>,
    ) -> Result<(), GameAppShellError> {
        let handle =
            self.handles.get(&organism_id.raw()).copied().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let phenotype =
            &self.residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?.phenotype;
        // A descendant can inherit a different branch capacity. Keep the exact
        // failing operation and dimensions after the trial archive is released.
        let branches = dendritic_branches.branches().len();
        let edges = vnext_sparse_edges.len();
        let context = |stage| {
            move |source| GameAppShellError::GermlineTopology {
                organism: organism_id,
                stage,
                neurons: phenotype.neuron_count(),
                branches,
                capacity: phenotype.cognitive_architecture().dendritic_branch_capacity(),
                edges,
                source,
            }
        };
        if branches > usize::from(phenotype.cognitive_architecture().dendritic_branch_capacity()) {
            return Err(context("dendritic capacity")(ScaffoldContractError::InvalidSparseProjectionSchema));
        }
        dendritic_branches
            .validate_for_neuron_count(phenotype.neuron_count())
            .map_err(context("dendritic validation"))?;
        vnext_config.validate_for_neuron_count(phenotype.neuron_count()).map_err(context("configuration"))?;
        alife_gpu_backend::GpuV11CausalState::validate_germline_edges(phenotype.neuron_count(), &vnext_sparse_edges)
            .map_err(context("sparse edge validation"))?;
        let causal = alife_gpu_backend::GpuV11CausalState::from_germline(
            phenotype,
            dendritic_branches,
            vnext_config,
            vnext_sparse_edges,
        )
        .map_err(context("inherited topology construction"))?;
        self.backend.restore_v11(handle, causal.checkpoint()).map_err(context("GPU restore"))?;
        Ok(())
    }

    pub fn resident_organism_ids(&self) -> Vec<OrganismId> {
        self.handles.keys().copied().map(OrganismId).collect()
    }

    pub fn live_hardware_receipt(&self) -> alife_gpu_backend::GpuHardwareReceipt {
        self.backend.backend().hardware_receipt().clone()
    }

    pub fn live_world(&self) -> &HeadlessWorld {
        &self.world
    }

    pub fn disable_semantic_prior(&mut self) {
        self.semantic_prior = None;
    }
}
