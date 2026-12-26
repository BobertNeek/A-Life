//! Bounded dendritic and structural state for the WGSL recurrent dispatch.

mod inherited;

use alife_core::cognitive_work::CognitiveWorkCounters;
use alife_core::{
    BrainCapacityClass, BrainPhenotype, CanonicalDigestBuilder, CoactivationEvidence, CognitiveWorkReceipt,
    DendriticBranch, DendriticBranchSet, DendriticInputRef, DendriticWorkReceipt, PhenotypeHash, ScaffoldContractError,
    StructuralPlasticityConfig, StructuralPlasticityState, StructuralWorkReceipt, VNextNeuralConfig,
    MAX_DENDRITIC_BRANCHES, MAX_DENDRITIC_BRANCHES_PER_NEURON, MAX_DENDRITIC_INPUTS, MAX_VNEXT_SPARSE_EDGES,
    VNEXT_KV_LEN,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const GPU_V11_CAUSAL_STATE_SCHEMA_VERSION: u16 = 1;
pub const GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION: u16 = 1;

const GPU_LIVE_TOPOLOGY_DIGEST_DOMAIN: &[u8] = b"alife.gpu.live-topology.v1";

/// Backend-owned semantic projection of the exact fixed-slot execution plan.
/// Absolute arena offsets are excluded so the checkpoint remains portable.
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
    pub fn recompute_canonical_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        let mut digest = CanonicalDigestBuilder::new(GPU_LIVE_TOPOLOGY_DIGEST_DOMAIN);
        digest.write_u16(self.schema_version);
        for word in self.phenotype_hash.0 {
            digest.write_u64(word);
        }
        digest.write_u32(self.neuron_count);
        digest.write_u32(self.total_synapse_count);
        digest.write_u32(self.recurrent_synapse_count);
        digest.write_u32(self.decoder_synapse_count);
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
            digest.write_sequence_len(values.len());
            for value in values {
                digest.write_u32(*value);
            }
        }
        Ok(digest.finish256())
    }

    pub fn validate_for_capacity(&self, capacity: &BrainCapacityClass) -> Result<(), ScaffoldContractError> {
        let recurrent = usize::try_from(self.recurrent_synapse_count)
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        let total = usize::try_from(self.total_synapse_count)
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        let decoder = usize::try_from(self.decoder_synapse_count)
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        let neuron_count =
            usize::try_from(self.neuron_count).map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        GpuV11CausalState::restore(self.v11_checkpoint.clone())?;
        if self.schema_version != GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION
            || self.phenotype_hash == PhenotypeHash([0; 4])
            || self.neuron_count == 0
            || self.neuron_count > capacity.execution().max_neurons()
            || self.total_synapse_count > capacity.execution().max_total_synapses()
            || self.recurrent_synapse_count > capacity.execution().max_recurrent_synapses()
            || self.recurrent_synapse_count.checked_add(self.decoder_synapse_count) != Some(self.total_synapse_count)
            || self.target_offsets.len() != neuron_count.saturating_add(1)
            || self.target_offsets.first().copied() != Some(0)
            || self.target_offsets.last().copied() != Some(self.recurrent_synapse_count)
            || self.target_offsets.windows(2).any(|pair| pair[0] > pair[1])
            || self.source_indices.len() != recurrent
            || self.route_indices.len() != recurrent
            || self.source_indices.iter().any(|source| *source >= self.neuron_count)
            || self.genetic_weight_bits.len() != total
            || self.alpha_bits.len() != total
            || self.genetic_weight_bits.iter().chain(&self.alpha_bits).any(|bits| !f32::from_bits(*bits).is_finite())
            || self.decoder_eligibility_metadata_words.is_empty() != (decoder == 0)
            || self.v11_checkpoint.neuron_count != self.neuron_count
            || self.v11_checkpoint.pending_lifetime_synapse.is_some()
            || self.canonical_digest != self.recompute_canonical_digest()?
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(())
    }
}

use alife_core::dendritic::validate_sparse_edges as validate_vnext_sparse_edges;
pub use alife_core::dendritic::SparseNeuralEdge as GpuV11SparseEdge;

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
    pub fn canonical_for_phenotype(phenotype: &BrainPhenotype) -> Result<Self, ScaffoldContractError> {
        Ok(GpuV11CausalState::for_phenotype(phenotype)?.checkpoint())
    }

    /// Remap the actual live graph and preserve the order of dendritic taps.
    pub fn transport_growth_topology(&self, anchors: &[u32], target_count: u32) -> Result<Self, ScaffoldContractError> {
        GpuV11CausalState::restore(self.clone())?;
        if self.pending_lifetime_synapse.is_some() || anchors.len() != self.neuron_count as usize {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let structural = self
            .structural
            .remap_growth_anchors(anchors, target_count)
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        let map = |index: u32| anchors[index as usize];
        let dendritic_branches = DendriticBranchSet::new(
            self.dendritic_branches
                .branches()
                .iter()
                .cloned()
                .map(|mut branch| {
                    branch.target = map(branch.target);
                    for tap in &mut branch.inputs {
                        tap.source = map(tap.source);
                    }
                    branch
                })
                .collect(),
        )?;
        let sparse_spans = self
            .sparse_spans
            .iter()
            .map(|span| GpuV11SparseSpan {
                target: map(span.target),
                edges: span
                    .edges
                    .iter()
                    .map(|edge| GpuV11SparseEdge { source: map(edge.source), target: map(edge.target), ..*edge })
                    .collect(),
            })
            .collect();
        let vnext_sparse_edges = self
            .vnext_sparse_edges
            .iter()
            .map(|edge| GpuV11SparseEdge { source: map(edge.source), target: map(edge.target), ..*edge })
            .collect();
        let grown = Self {
            neuron_count: target_count,
            dendritic_branches,
            structural,
            sparse_spans,
            vnext_sparse_edges,
            ..self.clone()
        };
        GpuV11CausalState::restore(grown.clone())?;
        Ok(grown)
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
    pub fn for_phenotype(phenotype: &BrainPhenotype) -> Result<Self, ScaffoldContractError> {
        if let Some(wiring) = phenotype.cognitive_architecture().inherited_wiring() {
            return Self::from_germline(
                phenotype,
                wiring.dendritic_branches.clone(),
                wiring.vnext_config,
                wiring.vnext_sparse_edges.clone(),
            );
        }
        let neuron_count = phenotype.neuron_count();
        let motor_start = phenotype.candidate_decoder().motor_start();
        let motor_width = phenotype.candidate_decoder().motor_width();
        let branch_count = usize::from(phenotype.cognitive_architecture_plan().dendritic_branch_capacity())
            .max(1)
            .min(usize::from(motor_width))
            .min(64);
        let mut branches = Vec::with_capacity(branch_count);
        for index in 0..branch_count {
            let target = motor_start + index as u32;
            if target >= neuron_count {
                return Err(ScaffoldContractError::GpuLayoutMismatch);
            }
            let second_source = if target + 1 < neuron_count { target + 1 } else { target.saturating_sub(1) };
            branches.push(DendriticBranch::new(
                target,
                -1.0,
                6.0,
                vec![DendriticInputRef::new(target, 1.0)?, DendriticInputRef::new(second_source, 1.0)?],
            )?);
        }
        Self::from_germline(phenotype, DendriticBranchSet::new(branches)?, VNextNeuralConfig::default(), Vec::new())
    }

    /// Compile a fresh life once from inherited wiring. Restore always takes
    /// the exact serialized topology and must never run this constructor.
    pub fn from_germline(
        phenotype: &BrainPhenotype,
        branches: DendriticBranchSet,
        config: VNextNeuralConfig,
        mut edges: Vec<GpuV11SparseEdge>,
    ) -> Result<Self, ScaffoldContractError> {
        let architecture = phenotype.cognitive_architecture_plan();
        let structural_edit_budget = u16::from(architecture.structural_edit_budget());
        let structural_config = StructuralPlasticityConfig {
            // A bounded shortlist is retained across phases. The full
            // inherited search budget applies to replay proposals.
            max_candidates_per_region: architecture
                .structural_candidate_budget()
                .min(alife_core::MAX_CANDIDATES_PER_REGION as u16),
            max_regions: 1,
            max_accepted_per_phase: structural_edit_budget,
            max_structural_edges: structural_edit_budget * 4,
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
    ) -> Result<Self, ScaffoldContractError> {
        if neuron_count == 0 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        validate_dendritic_branches(neuron_count, &dendritic_branches)?;
        let structural = StructuralPlasticityState::new(neuron_count, structural_config)
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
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

    pub fn vnext_sparse_edges(&self) -> &[GpuV11SparseEdge] {
        &self.vnext_sparse_edges
    }

    pub fn vnext_kv_scratchpad(&self) -> &[f32] {
        &self.vnext_kv_scratchpad
    }

    pub fn set_vnext_config(&mut self, config: VNextNeuralConfig) -> Result<(), ScaffoldContractError> {
        config.validate_for_neuron_count(self.neuron_count)?;
        self.vnext_config = config;
        if config.kv_scratchpad_enabled && self.vnext_kv_scratchpad.is_empty() {
            self.vnext_kv_scratchpad = vec![0.0; VNEXT_KV_LEN];
        } else if !config.kv_scratchpad_enabled {
            self.vnext_kv_scratchpad.clear();
        }
        Ok(())
    }

    pub fn validate_germline_edges(neuron_count: u32, edges: &[GpuV11SparseEdge]) -> Result<(), ScaffoldContractError> {
        validate_vnext_sparse_edges(neuron_count, edges)
    }

    pub fn set_vnext_sparse_edges(&mut self, mut edges: Vec<GpuV11SparseEdge>) -> Result<(), ScaffoldContractError> {
        validate_vnext_sparse_edges(self.neuron_count, &edges)?;
        edges.sort_by_key(|edge| (edge.target, edge.source, edge.route));
        self.vnext_sparse_edges = edges;
        Ok(())
    }

    pub fn set_vnext_kv_scratchpad(&mut self, kv: Vec<f32>) -> Result<(), ScaffoldContractError> {
        if !(kv.is_empty() || kv.len() == VNEXT_KV_LEN) || kv.iter().any(|v| !v.is_finite()) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        self.vnext_kv_scratchpad = kv;
        Ok(())
    }

    pub(crate) fn pending_lifetime_synapse(&self) -> Option<AddLifetimeSynapse> {
        self.pending_lifetime_synapse.clone()
    }

    pub(crate) fn clear_pending_lifetime_synapse(
        &mut self,
        expected: &AddLifetimeSynapse,
    ) -> Result<(), ScaffoldContractError> {
        if self.pending_lifetime_synapse.as_ref() != Some(expected) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.pending_lifetime_synapse = None;
        Ok(())
    }

    pub const fn last_work(&self) -> GpuV11WorkReceipt {
        self.last_work
    }

    pub(crate) fn record_gpu_recurrent_work(&mut self, work: GpuV11WorkReceipt) {
        self.last_work = work;
    }

    pub(crate) fn gpu_recurrent_work_receipt(
        &self,
        branches_evaluated: u32,
        inputs_evaluated: u32,
        gated_branches: u32,
        structural_edges_evaluated: u32,
    ) -> Result<GpuV11WorkReceipt, ScaffoldContractError> {
        if gated_branches > branches_evaluated {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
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

    pub fn set_dendritic_branches(&mut self, branches: DendriticBranchSet) -> Result<(), ScaffoldContractError> {
        validate_dendritic_branches(self.neuron_count, &branches)?;
        self.dendritic_branches = branches;
        Ok(())
    }

    /// Discover and admit bounded core candidates, then atomically rebuild
    /// the acquired spans, including candidates retained across phases.
    pub fn apply_structural_phase(
        &mut self,
        evidence: &[CoactivationEvidence],
    ) -> Result<GpuV11WorkReceipt, ScaffoldContractError> {
        if self.pending_lifetime_synapse.is_some()
            || evidence.iter().any(|item| item.source >= self.neuron_count || item.target >= self.neuron_count)
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        let mut next = self.clone();
        let _discovery = next
            .structural
            .discover_candidates(evidence)
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        let (structural, admitted) = next
            .structural
            .apply_structural_phase_with_admissions()
            .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;

        // A winner may be absent from this replay, or another region may
        // have proposed the same pair. Only the winning route is authoritative.
        let mut routes: BTreeMap<_, _> = self
            .sparse_spans
            .iter()
            .flat_map(|span| &span.edges)
            .map(|edge| ((edge.source, edge.target), edge.route))
            .collect();
        for item in &admitted {
            routes.insert((item.source, item.target), u32::from(item.region));
        }

        let mut rebuilt_by_target = BTreeMap::<u32, Vec<GpuV11SparseEdge>>::new();
        for (source, target, weight) in next.structural.connections() {
            if weight == 0.0 {
                continue;
            }
            let &route = routes.get(&(source, target)).ok_or(ScaffoldContractError::InvalidSparseProjectionSchema)?;
            rebuilt_by_target.entry(target).or_default().push(GpuV11SparseEdge { source, target, route, weight });
        }
        next.pending_lifetime_synapse = admitted.into_iter().find_map(|item| {
            let edge = rebuilt_by_target.get(&item.target)?.iter().find(|edge| edge.source == item.source)?;
            Some(AddLifetimeSynapse {
                source: edge.source,
                target: edge.target,
                route: edge.route,
                initial_weight: edge.weight,
                evidence: item,
            })
        });
        next.sparse_spans =
            rebuilt_by_target.into_iter().map(|(target, edges)| GpuV11SparseSpan { target, edges }).collect();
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

    pub fn restore(checkpoint: GpuV11Checkpoint) -> Result<Self, ScaffoldContractError> {
        if checkpoint.schema_version != GPU_V11_CAUSAL_STATE_SCHEMA_VERSION || checkpoint.neuron_count == 0 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        checkpoint.vnext_config.validate_for_neuron_count(checkpoint.neuron_count)?;
        validate_vnext_sparse_edges(checkpoint.neuron_count, &checkpoint.vnext_sparse_edges)?;
        if !(checkpoint.vnext_kv_scratchpad.is_empty() || checkpoint.vnext_kv_scratchpad.len() == VNEXT_KV_LEN)
            || checkpoint.vnext_kv_scratchpad.iter().any(|value| !value.is_finite())
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        let mut vnext_sparse_edges = checkpoint.vnext_sparse_edges;
        vnext_sparse_edges.sort_by_key(|edge| (edge.target, edge.source, edge.route));
        let state = Self {
            neuron_count: checkpoint.neuron_count,
            dendritic_branches: checkpoint.dendritic_branches,
            structural: checkpoint.structural,
            sparse_spans: checkpoint.sparse_spans,
            pending_lifetime_synapse: checkpoint.pending_lifetime_synapse,
            last_work: checkpoint.work,
            vnext_config: checkpoint.vnext_config,
            vnext_sparse_edges,
            vnext_kv_scratchpad: checkpoint.vnext_kv_scratchpad,
        };
        validate_dendritic_branches(state.neuron_count, &state.dendritic_branches)?;
        if state.sparse_spans.iter().any(|span| {
            span.target >= state.neuron_count
                || span.edges.iter().any(|edge| {
                    edge.source >= state.neuron_count
                        || edge.target != span.target
                        || edge.route > u16::MAX as u32
                        || !edge.weight.is_finite()
                })
        }) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if let Some(pending) = &state.pending_lifetime_synapse {
            let present = state.sparse_spans.iter().any(|span| {
                span.target == pending.target
                    && span.edges.iter().any(|edge| {
                        edge.source == pending.source
                            && edge.target == pending.target
                            && edge.weight == pending.initial_weight
                    })
            });
            if pending.source >= state.neuron_count
                || pending.target >= state.neuron_count
                || !pending.initial_weight.is_finite()
                || pending.evidence.source != pending.source
                || pending.evidence.target != pending.target
                || pending.route != pending.evidence.region as u32
                || !present
            {
                return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
            }
        }
        Ok(state)
    }

    fn make_cognitive_receipt(&self) -> Result<CognitiveWorkReceipt, ScaffoldContractError> {
        let structural = self.last_work.structural;
        let structural_work_units = u64::from(structural.candidate_comparisons)
            .saturating_add(u64::from(structural.candidates_kept))
            .saturating_add(u64::from(structural.accepted_edges))
            .saturating_add(u64::from(structural.pruned_edges))
            .saturating_add(u64::from(structural.active_edges));
        self.make_cognitive_receipt_for(
            self.last_work.dendritic.work_units,
            u32::try_from(structural_work_units).map_err(|_| ScaffoldContractError::ScalarOutOfRange)?,
        )
    }

    fn make_cognitive_receipt_for(
        &self,
        dendritic_work_units: u32,
        structural_work_units: u32,
    ) -> Result<CognitiveWorkReceipt, ScaffoldContractError> {
        CognitiveWorkCounters::new(
            0,
            0,
            u64::from(dendritic_work_units),
            0,
            0,
            0,
            0,
            0,
            0,
            u64::from(structural_work_units),
            0,
            0,
        )
        .and_then(|counters| counters.into_receipt())
    }
}

fn validate_dendritic_branches(neuron_count: u32, branches: &DendriticBranchSet) -> Result<(), ScaffoldContractError> {
    if branches.branches().len() > MAX_DENDRITIC_BRANCHES {
        return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
    }
    let mut previous_target = None;
    let mut branches_for_target = 0_usize;
    for branch in branches.branches() {
        if branch.target >= neuron_count
            || branch.inputs.is_empty()
            || branch.inputs.len() > MAX_DENDRITIC_INPUTS
            || !branch.threshold.is_finite()
            || !branch.output_gain.is_finite()
            || branch.inputs.iter().any(|input| input.source >= neuron_count || !input.weight.is_finite())
            || previous_target.is_some_and(|previous| branch.target < previous)
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if previous_target == Some(branch.target) {
            branches_for_target += 1;
        } else {
            previous_target = Some(branch.target);
            branches_for_target = 1;
        }
        if branches_for_target > MAX_DENDRITIC_BRANCHES_PER_NEURON {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{DendriticBranch, DendriticInputRef};

    #[test]
    fn retained_candidate_reaches_the_sparse_plan_after_restore_without_new_evidence() {
        // The first two ranked proposals from R86 seed 21419, resident 5,
        // age 15. Only one edit fits in a phase. The second phase is a
        // device-free contract probe, not an observed sleep cycle.
        let proposal = |source, target| CoactivationEvidence {
            region: 0,
            source,
            target,
            coactivation: 1,
            eligibility: 31_129,
            concept_gap_support: 0,
        };
        let first = proposal(0, 1072);
        let retained = proposal(256, 1776);
        let mut state = GpuV11CausalState::new(
            2048,
            DendriticBranchSet::new(Vec::new()).unwrap(),
            StructuralPlasticityConfig {
                max_regions: 1,
                max_accepted_per_phase: 1,
                max_structural_edges: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let work = state.apply_structural_phase(&[first, retained]).unwrap();
        assert_eq!(work.structural.candidates_kept, 1);
        let pending = state.pending_lifetime_synapse().unwrap();
        assert_eq!(pending.evidence, first);
        state.clear_pending_lifetime_synapse(&pending).unwrap();
        let mut state = GpuV11CausalState::restore(state.checkpoint()).unwrap();
        let work = state.apply_structural_phase(&[]).unwrap();
        assert_eq!(work.structural.accepted_edges, 1);
        assert_eq!(work.structural.active_edges, 2);
        let edges = state.sparse_spans().iter().flat_map(|span| &span.edges).collect::<Vec<_>>();
        assert_eq!(edges.len(), 2);
        assert_eq!((edges[1].source, edges[1].target, edges[1].route), (256, 1776, 0));
        assert_eq!(state.pending_lifetime_synapse().unwrap().evidence, retained);
    }

    #[test]
    fn structural_routes_follow_winners_and_never_reassign_existing_edges() {
        let mut state = GpuV11CausalState::new(
            8,
            DendriticBranchSet::new(Vec::new()).unwrap(),
            StructuralPlasticityConfig::default(),
        )
        .unwrap();
        let weaker = CoactivationEvidence {
            region: 1,
            source: 2,
            target: 5,
            coactivation: 1,
            eligibility: 4,
            concept_gap_support: 0,
        };
        let winner = CoactivationEvidence { region: 3, eligibility: 30, ..weaker };
        let other = CoactivationEvidence { region: 2, source: 4, ..weaker };
        let work = state.apply_structural_phase(&[weaker, other, winner]).unwrap();
        assert_eq!(work.structural.accepted_edges, 2);
        let pending = state.pending_lifetime_synapse().unwrap();
        assert_eq!(pending.evidence, winner);
        state.clear_pending_lifetime_synapse(&pending).unwrap();
        assert_eq!(state.sparse_spans()[0].edges[0].route, 3);
        assert_eq!(state.sparse_spans()[0].edges[1].route, 2);
        let before = state.sparse_spans().to_vec();
        state.apply_structural_phase(&[weaker]).unwrap();
        assert_eq!(state.sparse_spans(), before);
        assert!(state.pending_lifetime_synapse().is_none());

        // An orphaned legacy connection has no authoritative route. Do not
        // silently drop it or guess its route from unrelated fresh evidence.
        state.sparse_spans.clear();
        let original = state.checkpoint();
        assert_eq!(state.apply_structural_phase(&[weaker]), Err(ScaffoldContractError::InvalidSparseProjectionSchema));
        assert_eq!(state.checkpoint(), original);
    }

    #[test]
    fn restore_rejects_dendritic_indices_outside_the_neuron_layout() {
        let state = GpuV11CausalState::new(
            8,
            DendriticBranchSet::new(Vec::new()).unwrap(),
            StructuralPlasticityConfig::default(),
        )
        .unwrap();
        let mut checkpoint = state.checkpoint();
        checkpoint.dendritic_branches = DendriticBranchSet::new(vec![DendriticBranch::new(
            8,
            1.0,
            1.0,
            vec![DendriticInputRef::new(0, 1.0).unwrap()],
        )
        .unwrap()])
        .unwrap();

        assert!(GpuV11CausalState::restore(checkpoint).is_err());
    }
}
