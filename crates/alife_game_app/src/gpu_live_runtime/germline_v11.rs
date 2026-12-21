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
        let mut causal =
            alife_gpu_backend::GpuV11CausalState::for_phenotype(phenotype).map_err(context("construction"))?;
        causal.set_dendritic_branches(dendritic_branches).map_err(context("dendritic validation"))?;
        causal.set_vnext_config(vnext_config).map_err(context("configuration"))?;
        causal.set_vnext_sparse_edges(vnext_sparse_edges).map_err(context("sparse edge validation"))?;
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
