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
        let handle = self
            .handles
            .get(&organism_id.raw())
            .copied()
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let phenotype = &self
            .residents
            .get(&organism_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .phenotype;
        let mut causal = alife_gpu_backend::GpuV11CausalState::for_phenotype(phenotype)?;
        causal.set_dendritic_branches(dendritic_branches)?;
        causal.set_vnext_config(vnext_config)?;
        causal.set_vnext_sparse_edges(vnext_sparse_edges)?;
        self.backend.restore_v11(handle, causal.checkpoint())?;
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
