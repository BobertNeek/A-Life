//! Bounded dendritic and structural state for the WGSL recurrent dispatch.

mod inherited;

use crate::write_u32_seq;
use alife_core::dendritic::validate_sparse_edges as validate_vnext_sparse_edges;
pub use alife_core::dendritic::SparseNeuralEdge as GpuV11SparseEdge;
use alife_core::{
    BrainCapacityClass, BrainPhenotype, CanonicalDigestBuilder, CoactivationEvidence, CognitiveWorkReceipt,
    ContractError, ContractResult, DendriticBranch, DendriticBranchSet, DendriticInputRef, DendriticWorkReceipt,
    PhenotypeHash, StructuralPlasticityConfig, StructuralPlasticityState, StructuralWorkReceipt, VNextNeuralConfig,
    VNEXT_KV_LEN,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const GPU_V11_CAUSAL_STATE_SCHEMA_VERSION: u16 = 1;
pub const GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION: u16 = 1;
const GPU_LIVE_TOPOLOGY_DIGEST_DOMAIN: &[u8] = b"alife.gpu.live-topology.v1";
const ERR_SPARSE: ContractError = ContractError::InvalidSparseProjectionSchema;

/// Backend-owned semantic projection of the exact fixed-slot execution plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuLiveTopologyCheckpointV1 {
    pub schema_version: u16,
    pub phenotype_hash: PhenotypeHash,
    pub neuron_count: u32,
    pub total_synapse_count: u32,
    pub recurrent_synapse_count: u32,
    pub decoder_synapse_count: u32,
    pub target_offsets: Vec<u32>,
    pub source_indices: Vec<u32>,
    pub route_indices: Vec<u32>,
    pub genetic_weight_bits: Vec<u32>,
    pub alpha_bits: Vec<u32>,
    pub synapse_learning_metadata_words: Vec<u32>,
    pub decoder_eligibility_metadata_words: Vec<u32>,
    pub decoder_synapse_starts: Vec<u32>,
    pub decoder_weight_global_synapse_ids: Vec<u32>,
    pub memory_weight_indices: Vec<u32>,
    pub v11_checkpoint: GpuV11Checkpoint,
    pub canonical_digest: [u64; 4],
}

impl GpuLiveTopologyCheckpointV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(GPU_LIVE_TOPOLOGY_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u32s(&[
            self.neuron_count,
            self.total_synapse_count,
            self.recurrent_synapse_count,
            self.decoder_synapse_count,
        ]);
        for values in [
            &self.target_offsets,
            &self.source_indices,
            &self.route_indices,
            &self.genetic_weight_bits,
            &self.alpha_bits,
            &self.synapse_learning_metadata_words,
            &self.decoder_eligibility_metadata_words,
            &self.decoder_synapse_starts,
            &self.decoder_weight_global_synapse_ids,
            &self.memory_weight_indices,
        ] {
            write_u32_seq(&mut d, values);
        }
        Ok(d.finish256())
    }

    pub fn validate_for_capacity(&self, capacity: &BrainCapacityClass) -> ContractResult<()> {
        let to_u = |v: u32| usize::try_from(v).map_err(|_| ERR_SPARSE);
        let (rec, total, dec, n) = (
            to_u(self.recurrent_synapse_count)?,
            to_u(self.total_synapse_count)?,
            to_u(self.decoder_synapse_count)?,
            to_u(self.neuron_count)?,
        );
        GpuV11CausalState::restore(self.v11_checkpoint.clone())?;
        alife_core::reject_if(
            self.schema_version != GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION
                || self.phenotype_hash == PhenotypeHash([0; 4])
                || self.neuron_count == 0
                || self.neuron_count > capacity.execution().max_neurons()
                || self.total_synapse_count > capacity.execution().max_total_synapses()
                || self.recurrent_synapse_count > capacity.execution().max_recurrent_synapses()
                || self.recurrent_synapse_count.checked_add(self.decoder_synapse_count)
                    != Some(self.total_synapse_count)
                || self.target_offsets.len() != n.saturating_add(1)
                || self.target_offsets.first().copied() != Some(0)
                || self.target_offsets.last().copied() != Some(self.recurrent_synapse_count)
                || self.target_offsets.windows(2).any(|p| p[0] > p[1])
                || self.source_indices.len() != rec
                || self.route_indices.len() != rec
                || self.source_indices.iter().any(|&s| s >= self.neuron_count)
                || self.genetic_weight_bits.len() != total
                || self.alpha_bits.len() != total
                || self.genetic_weight_bits.iter().chain(&self.alpha_bits).any(|&b| !f32::from_bits(b).is_finite())
                || self.decoder_eligibility_metadata_words.is_empty() != (dec == 0)
                || self.v11_checkpoint.neuron_count != self.neuron_count
                || self.v11_checkpoint.pending_lifetime_synapse.is_some()
                || self.canonical_digest != self.recompute_canonical_digest()?,
            ERR_SPARSE,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddLifetimeSynapse {
    pub source: u32,
    pub target: u32,
    pub route: u32,
    pub initial_weight: f32,
    pub evidence: CoactivationEvidence,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuV11SparseSpan {
    pub target: u32,
    pub edges: Vec<GpuV11SparseEdge>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuV11WorkReceipt {
    pub dendritic: DendriticWorkReceipt,
    pub structural: StructuralWorkReceipt,
    pub cognitive: CognitiveWorkReceipt,
}

#[cfg(feature = "gpu-tests")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuV11MutableStateProbe {
    pub lifetime_weight_banks: [u32; 2],
    pub fast_weight_banks: [u32; 2],
    pub decoder_eligibility_banks: [u32; 2],
    pub activation_sides: [u32; 2],
}

impl Default for GpuV11WorkReceipt {
    fn default() -> Self {
        Self {
            dendritic: DendriticWorkReceipt::default(),
            structural: StructuralWorkReceipt {
                candidate_comparisons: 0,
                candidates_kept: 0,
                accepted_edges: 0,
                pruned_edges: 0,
                active_edges: 0,
                deterministic_digest: 0,
            },
            cognitive: CognitiveWorkReceipt::zero(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuV11Checkpoint {
    pub schema_version: u16,
    pub neuron_count: u32,
    pub dendritic_branches: DendriticBranchSet,
    pub structural: StructuralPlasticityState,
    pub sparse_spans: Vec<GpuV11SparseSpan>,
    #[serde(default)]
    pub pending_lifetime_synapse: Option<AddLifetimeSynapse>,
    pub work: GpuV11WorkReceipt,
    #[serde(default)]
    pub vnext_config: VNextNeuralConfig,
    #[serde(default)]
    pub vnext_sparse_edges: Vec<GpuV11SparseEdge>,
    #[serde(default)]
    pub vnext_kv_scratchpad: Vec<f32>,
}

impl GpuV11Checkpoint {
    pub fn canonical_for_phenotype(phenotype: &BrainPhenotype) -> ContractResult<Self> {
        Ok(GpuV11CausalState::for_phenotype(phenotype)?.checkpoint())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuV11CausalState {
    neuron_count: u32,
    dendritic_branches: DendriticBranchSet,
    structural: StructuralPlasticityState,
    sparse_spans: Vec<GpuV11SparseSpan>,
    #[serde(default)]
    pending_lifetime_synapse: Option<AddLifetimeSynapse>,
    last_work: GpuV11WorkReceipt,
    #[serde(default)]
    vnext_config: VNextNeuralConfig,
    #[serde(default)]
    vnext_sparse_edges: Vec<GpuV11SparseEdge>,
    #[serde(default)]
    vnext_kv_scratchpad: Vec<f32>,
}

impl GpuV11CausalState {
    pub fn for_phenotype(phenotype: &BrainPhenotype) -> ContractResult<Self> {
        if let Some(w) = phenotype.cognitive_architecture().inherited_wiring() {
            return Self::from_germline(
                phenotype,
                w.dendritic_branches.clone(),
                w.vnext_config,
                w.vnext_sparse_edges.clone(),
            );
        }
        let n = phenotype.neuron_count();
        let motor_start = phenotype.candidate_decoder().motor_start();
        let count = usize::from(phenotype.cognitive_architecture_plan().dendritic_branch_capacity())
            .max(1)
            .min(usize::from(phenotype.candidate_decoder().motor_width()))
            .min(64);
        let branches = (0..count)
            .map(|i| {
                let target = motor_start + i as u32;
                bail_if!(target >= n, ContractError::GpuLayoutMismatch);
                let second = if target + 1 < n { target + 1 } else { target.saturating_sub(1) };
                DendriticBranch::new(
                    target,
                    -1.0,
                    6.0,
                    vec![DendriticInputRef::new(target, 1.0)?, DendriticInputRef::new(second, 1.0)?],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_germline(phenotype, DendriticBranchSet::new(branches)?, VNextNeuralConfig::default(), Vec::new())
    }

    pub fn from_germline(
        phenotype: &BrainPhenotype,
        branches: DendriticBranchSet,
        config: VNextNeuralConfig,
        mut edges: Vec<GpuV11SparseEdge>,
    ) -> ContractResult<Self> {
        let arch = phenotype.cognitive_architecture_plan();
        let edit_budget = u16::from(arch.structural_edit_budget());
        let structural_config = StructuralPlasticityConfig {
            max_candidates_per_region: arch
                .structural_candidate_budget()
                .min(alife_core::MAX_CANDIDATES_PER_REGION as u16),
            max_regions: 1,
            max_accepted_per_phase: edit_budget,
            max_structural_edges: edit_budget * 4,
            min_candidate_score: 2,
            prune_score_below: 1,
        };
        let branches = inherited::build_branches(phenotype, branches)?;
        inherited::append_regional_connections(phenotype, &mut edges)?;
        let mut state = Self::new(phenotype.neuron_count(), branches, structural_config)?;
        state.set_vnext_config(config)?;
        state.set_vnext_sparse_edges(edges)?;
        Ok(state)
    }

    pub fn new(
        neuron_count: u32,
        dendritic_branches: DendriticBranchSet,
        structural_config: StructuralPlasticityConfig,
    ) -> ContractResult<Self> {
        bail_if!(neuron_count == 0, ERR_SPARSE);
        dendritic_branches.validate_for_neuron_count(neuron_count)?;
        let structural = StructuralPlasticityState::new(neuron_count, structural_config).map_err(|_| ERR_SPARSE)?;
        Ok(Self {
            neuron_count,
            dendritic_branches,
            structural,
            sparse_spans: Vec::new(),
            pending_lifetime_synapse: None,
            last_work: GpuV11WorkReceipt::default(),
            vnext_config: VNextNeuralConfig::default(),
            vnext_sparse_edges: Vec::new(),
            vnext_kv_scratchpad: Vec::new(),
        })
    }

    pub fn dendritic_branches(&self) -> &DendriticBranchSet {
        &self.dendritic_branches
    }
    pub fn sparse_spans(&self) -> &[GpuV11SparseSpan] {
        &self.sparse_spans
    }
    pub const fn vnext_config(&self) -> &VNextNeuralConfig {
        &self.vnext_config
    }
    alife_core::slice_getters! { vnext_sparse_edges: &[GpuV11SparseEdge], vnext_kv_scratchpad: &[f32] }
    pub const fn last_work(&self) -> GpuV11WorkReceipt {
        self.last_work
    }
    pub(crate) fn pending_lifetime_synapse(&self) -> Option<AddLifetimeSynapse> {
        self.pending_lifetime_synapse.clone()
    }
    pub(crate) fn record_gpu_recurrent_work(&mut self, work: GpuV11WorkReceipt) {
        self.last_work = work;
    }

    pub fn set_vnext_config(&mut self, config: VNextNeuralConfig) -> ContractResult<()> {
        config.validate_for_neuron_count(self.neuron_count)?;
        self.vnext_config = config;
        if config.kv_scratchpad_enabled && self.vnext_kv_scratchpad.is_empty() {
            self.vnext_kv_scratchpad = vec![0.0; VNEXT_KV_LEN];
        } else if !config.kv_scratchpad_enabled {
            self.vnext_kv_scratchpad.clear();
        }
        Ok(())
    }

    pub fn validate_germline_edges(neuron_count: u32, edges: &[GpuV11SparseEdge]) -> ContractResult<()> {
        validate_vnext_sparse_edges(neuron_count, edges)
    }

    pub fn set_vnext_sparse_edges(&mut self, mut edges: Vec<GpuV11SparseEdge>) -> ContractResult<()> {
        validate_vnext_sparse_edges(self.neuron_count, &edges)?;
        edges.sort_by_key(|e| (e.target, e.source, e.route));
        self.vnext_sparse_edges = edges;
        Ok(())
    }

    pub fn set_vnext_kv_scratchpad(&mut self, kv: Vec<f32>) -> ContractResult<()> {
        bail_if!(!(kv.is_empty() || kv.len() == VNEXT_KV_LEN) || kv.iter().any(|v| !v.is_finite()), ERR_SPARSE);
        self.vnext_kv_scratchpad = kv;
        Ok(())
    }

    pub(crate) fn clear_pending_lifetime_synapse(&mut self, expected: &AddLifetimeSynapse) -> ContractResult<()> {
        bail_if!(
            self.pending_lifetime_synapse.as_ref() != Some(expected),
            ContractError::ConsolidationGenerationMismatch
        );
        self.pending_lifetime_synapse = None;
        Ok(())
    }

    pub(crate) fn gpu_recurrent_work_receipt(
        &self,
        branches_evaluated: u32,
        inputs_evaluated: u32,
        gated_branches: u32,
        structural_edges_evaluated: u32,
    ) -> ContractResult<GpuV11WorkReceipt> {
        bail_if!(gated_branches > branches_evaluated, ERR_SPARSE);
        let mut work = self.last_work;
        work.dendritic = DendriticWorkReceipt {
            branches_evaluated,
            inputs_evaluated,
            gated_branches,
            work_units: branches_evaluated.saturating_add(inputs_evaluated),
        };
        work.cognitive = self.make_cognitive_receipt_for(work.dendritic.work_units, structural_edges_evaluated)?;
        Ok(work)
    }

    pub fn set_dendritic_branches(&mut self, branches: DendriticBranchSet) -> ContractResult<()> {
        branches.validate_for_neuron_count(self.neuron_count)?;
        self.dendritic_branches = branches;
        Ok(())
    }

    pub fn apply_structural_phase(&mut self, evidence: &[CoactivationEvidence]) -> ContractResult<GpuV11WorkReceipt> {
        bail_if!(
            self.pending_lifetime_synapse.is_some()
                || evidence.iter().any(|e| e.source >= self.neuron_count || e.target >= self.neuron_count),
            ERR_SPARSE
        );
        let mut next = self.clone();
        let _ = next.structural.discover_candidates(evidence).map_err(|_| ERR_SPARSE)?;
        let (structural, admitted) =
            next.structural.apply_structural_phase_with_admissions().map_err(|_| ERR_SPARSE)?;
        let mut routes: BTreeMap<_, _> =
            self.sparse_spans.iter().flat_map(|s| &s.edges).map(|e| ((e.source, e.target), e.route)).collect();
        for item in &admitted {
            routes.insert((item.source, item.target), u32::from(item.region));
        }
        let mut by_target = BTreeMap::<u32, Vec<GpuV11SparseEdge>>::new();
        for (source, target, weight) in next.structural.connections() {
            if weight == 0.0 {
                continue;
            }
            let &route = routes.get(&(source, target)).ok_or(ERR_SPARSE)?;
            by_target.entry(target).or_default().push(GpuV11SparseEdge { source, target, route, weight });
        }
        next.pending_lifetime_synapse = admitted.into_iter().find_map(|item| {
            let e = by_target.get(&item.target)?.iter().find(|e| e.source == item.source)?;
            Some(AddLifetimeSynapse {
                source: e.source,
                target: e.target,
                route: e.route,
                initial_weight: e.weight,
                evidence: item,
            })
        });
        next.sparse_spans = by_target.into_iter().map(|(target, edges)| GpuV11SparseSpan { target, edges }).collect();
        next.last_work.structural = structural;
        next.last_work.cognitive = next.make_cognitive_receipt()?;
        *self = next;
        Ok(self.last_work)
    }

    pub fn checkpoint(&self) -> GpuV11Checkpoint {
        GpuV11Checkpoint {
            schema_version: GPU_V11_CAUSAL_STATE_SCHEMA_VERSION,
            neuron_count: self.neuron_count,
            dendritic_branches: self.dendritic_branches.clone(),
            structural: self.structural.clone(),
            sparse_spans: self.sparse_spans.clone(),
            pending_lifetime_synapse: self.pending_lifetime_synapse.clone(),
            work: self.last_work,
            vnext_config: self.vnext_config,
            vnext_sparse_edges: self.vnext_sparse_edges.clone(),
            vnext_kv_scratchpad: self.vnext_kv_scratchpad.clone(),
        }
    }

    pub fn restore(cp: GpuV11Checkpoint) -> ContractResult<Self> {
        bail_if!(cp.schema_version != GPU_V11_CAUSAL_STATE_SCHEMA_VERSION || cp.neuron_count == 0, ERR_SPARSE);
        cp.vnext_config.validate_for_neuron_count(cp.neuron_count)?;
        validate_vnext_sparse_edges(cp.neuron_count, &cp.vnext_sparse_edges)?;
        bail_if!(
            !(cp.vnext_kv_scratchpad.is_empty() || cp.vnext_kv_scratchpad.len() == VNEXT_KV_LEN)
                || cp.vnext_kv_scratchpad.iter().any(|v| !v.is_finite()),
            ERR_SPARSE
        );
        let mut vnext_sparse_edges = cp.vnext_sparse_edges;
        vnext_sparse_edges.sort_by_key(|e| (e.target, e.source, e.route));
        let state = Self {
            neuron_count: cp.neuron_count,
            dendritic_branches: cp.dendritic_branches,
            structural: cp.structural,
            sparse_spans: cp.sparse_spans,
            pending_lifetime_synapse: cp.pending_lifetime_synapse,
            last_work: cp.work,
            vnext_config: cp.vnext_config,
            vnext_sparse_edges,
            vnext_kv_scratchpad: cp.vnext_kv_scratchpad,
        };
        state.dendritic_branches.validate_for_neuron_count(state.neuron_count)?;
        bail_if!(
            state.sparse_spans.iter().any(|s| {
                s.target >= state.neuron_count
                    || s.edges.iter().any(|e| {
                        e.source >= state.neuron_count
                            || e.target != s.target
                            || e.route > u16::MAX as u32
                            || !e.weight.is_finite()
                    })
            }),
            ERR_SPARSE
        );
        if let Some(p) = &state.pending_lifetime_synapse {
            let present = state.sparse_spans.iter().any(|s| {
                s.target == p.target
                    && s.edges
                        .iter()
                        .any(|e| e.source == p.source && e.target == p.target && e.weight == p.initial_weight)
            });
            bail_if!(
                p.source >= state.neuron_count
                    || p.target >= state.neuron_count
                    || !p.initial_weight.is_finite()
                    || p.evidence.source != p.source
                    || p.evidence.target != p.target
                    || p.route != p.evidence.region as u32
                    || !present,
                ERR_SPARSE
            );
        }
        Ok(state)
    }

    fn make_cognitive_receipt(&self) -> ContractResult<CognitiveWorkReceipt> {
        let s = self.last_work.structural;
        let units = [s.candidates_kept, s.accepted_edges, s.pruned_edges, s.active_edges]
            .into_iter()
            .fold(u64::from(s.candidate_comparisons), |acc, v| acc + u64::from(v));
        self.make_cognitive_receipt_for(
            self.last_work.dendritic.work_units,
            u32::try_from(units).map_err(|_| ContractError::ScalarOutOfRange)?,
        )
    }

    fn make_cognitive_receipt_for(&self, dendritic: u32, structural: u32) -> ContractResult<CognitiveWorkReceipt> {
        CognitiveWorkReceipt {
            dendritic_ops: u64::from(dendritic),
            structural_ops: u64::from(structural),
            ..CognitiveWorkReceipt::zero()
        }
        .with_computed_total()
    }
}
