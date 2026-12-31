use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{validate_finite, ContractError::InvalidSparseProjectionSchema, ContractResult};

pub const MAX_DENDRITIC_INPUTS: usize = 32;
pub const MAX_DENDRITIC_BRANCHES: usize = 4096;
pub const MAX_DENDRITIC_BRANCHES_PER_NEURON: usize = 16;
pub const MAX_VNEXT_SPARSE_EDGES: usize = 1024;
pub const VNEXT_KV_DIM: usize = 16;
pub const VNEXT_KV_LEN: usize = VNEXT_KV_DIM * VNEXT_KV_DIM;
pub const VNEXT_MAX_MICROSTEPS: u8 = 8;

pub const fn max_dendritic_branches(_neuron_count: u32) -> usize {
    MAX_DENDRITIC_BRANCHES
}
pub const fn max_vnext_sparse_edges(_neuron_count: u32) -> usize {
    MAX_VNEXT_SPARSE_EDGES
}

/// Opt-in vNext neural substrate configuration. All features are disabled by default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VNextNeuralConfig {
    pub gated_only_dendritic_atp: bool,
    pub max_ponder_microsteps: u8,
    pub ponder_conflict_margin: f32,
    pub silent_inner_speech: bool,
    pub inner_speech_gain: f32,
    pub kv_scratchpad_enabled: bool,
    pub kv_decay: f32,
    pub kv_write_gain: f32,
    pub kv_read_gain: f32,
    pub kv_write_gate_neuron: u32,
    pub kv_reset_gate_neuron: u32,
    pub consequence_rollout_enabled: bool,
    pub consequence_rollout_gain: f32,
    pub semantic_role_summary_enabled: bool,
    pub semantic_role_gain: f32,
    pub lexical_mirror_enabled: bool,
    pub lexical_mirror_gain: f32,
}

impl Default for VNextNeuralConfig {
    fn default() -> Self {
        Self {
            gated_only_dendritic_atp: false,
            max_ponder_microsteps: 4,
            ponder_conflict_margin: 0.0,
            silent_inner_speech: false,
            inner_speech_gain: 0.0,
            kv_scratchpad_enabled: false,
            kv_decay: 0.995,
            kv_write_gain: 0.0,
            kv_read_gain: 0.0,
            kv_write_gate_neuron: 1648,
            kv_reset_gate_neuron: 1649,
            consequence_rollout_enabled: false,
            consequence_rollout_gain: 0.0,
            semantic_role_summary_enabled: false,
            semantic_role_gain: 0.0,
            lexical_mirror_enabled: false,
            lexical_mirror_gain: 0.0,
        }
    }
}

impl VNextNeuralConfig {
    pub const FLAG_GATED_ONLY_DENDRITIC_ATP: u32 = 1 << 0;
    pub const FLAG_SILENT_INNER_SPEECH: u32 = 1 << 1;
    pub const FLAG_KV_SCRATCHPAD: u32 = 1 << 2;
    pub const FLAG_CONSEQUENCE_ROLLOUT: u32 = 1 << 3;
    pub const FLAG_SPARSE_EDGES: u32 = 1 << 4;
    pub const FLAG_SEMANTIC_ROLE_SUMMARY: u32 = 1 << 5;
    pub const FLAG_LEXICAL_MIRROR: u32 = 1 << 6;

    pub fn requested_ponder_microsteps(&self, frame: &crate::PerceptionFrame) -> Option<u8> {
        let (drives, sensory) = (&frame.homeostasis().drives, frame.sensory());
        (self.max_ponder_microsteps > 4
            && (drives.pain > 0.05
                || drives.fear > 0.25
                || sensory.language_context.heard_tokens.iter().any(Option::is_some)
                || sensory.channels.tactile_contact[7] > 0.05))
            .then_some(self.max_ponder_microsteps)
    }
    pub const fn is_enabled(&self) -> bool {
        self.gated_only_dendritic_atp
            || self.max_ponder_microsteps > 4
            || self.silent_inner_speech
            || self.kv_scratchpad_enabled
            || self.consequence_rollout_enabled
            || self.semantic_role_summary_enabled
            || self.lexical_mirror_enabled
    }
    pub const fn flags_u32(&self, has_sparse_edges: bool) -> u32 {
        (if self.gated_only_dendritic_atp { Self::FLAG_GATED_ONLY_DENDRITIC_ATP } else { 0 })
            | (if self.silent_inner_speech { Self::FLAG_SILENT_INNER_SPEECH } else { 0 })
            | (if self.kv_scratchpad_enabled { Self::FLAG_KV_SCRATCHPAD } else { 0 })
            | (if self.consequence_rollout_enabled { Self::FLAG_CONSEQUENCE_ROLLOUT } else { 0 })
            | (if has_sparse_edges { Self::FLAG_SPARSE_EDGES } else { 0 })
            | (if self.semantic_role_summary_enabled { Self::FLAG_SEMANTIC_ROLE_SUMMARY } else { 0 })
            | (if self.lexical_mirror_enabled { Self::FLAG_LEXICAL_MIRROR } else { 0 })
    }
    const fn scalar_params(&self) -> [f32; 8] {
        [
            self.ponder_conflict_margin,
            self.inner_speech_gain,
            self.kv_decay,
            self.kv_write_gain,
            self.kv_read_gain,
            self.consequence_rollout_gain,
            self.semantic_role_gain,
            self.lexical_mirror_gain,
        ]
    }
    pub fn validate_for_neuron_count(&self, neuron_count: u32) -> ContractResult<()> {
        let bad = InvalidSparseProjectionSchema;
        bail_if!(!(4..=VNEXT_MAX_MICROSTEPS).contains(&self.max_ponder_microsteps), bad);
        for v in self.scalar_params() {
            validate_finite(v)?;
        }
        crate::reject_if(
            self.ponder_conflict_margin < 0.0
                || !(0.0..=1.0).contains(&self.kv_decay)
                || (self.kv_scratchpad_enabled
                    && (neuron_count <= 1680
                        || self.kv_write_gate_neuron >= neuron_count
                        || self.kv_reset_gate_neuron >= neuron_count))
                || (self.silent_inner_speech && neuron_count <= 1648)
                || (self.consequence_rollout_enabled && neuron_count <= 968)
                || (self.semantic_role_summary_enabled && neuron_count < 2048)
                || (self.lexical_mirror_enabled && neuron_count < 1872),
            bad,
        )
    }
}

validated_record! {
    strict
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct DendriticInputRef {
        pub source: u32,
        pub weight: f32,
    } => validate_decoded
}

impl DendriticInputRef {
    pub fn new(source: u32, weight: f32) -> ContractResult<Self> {
        let value = Self { source, weight };
        value.validate_decoded()?;
        Ok(value)
    }
    fn validate_decoded(&self) -> ContractResult<()> {
        validate_finite(self.weight).map(|_| ())
    }
}

validated_record! {
    strict
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct DendriticBranch {
        pub target: u32,
        pub threshold: f32,
        pub output_gain: f32,
        pub inputs: Vec<DendriticInputRef>,
    } => validate_metadata
}

impl DendriticBranch {
    pub fn new(target: u32, threshold: f32, output_gain: f32, inputs: Vec<DendriticInputRef>) -> ContractResult<Self> {
        let branch = Self { target, threshold, output_gain, inputs };
        branch.validate_metadata()?;
        Ok(branch)
    }
    fn validate_metadata(&self) -> ContractResult<()> {
        bail_if!(self.inputs.is_empty() || self.inputs.len() > MAX_DENDRITIC_INPUTS, InvalidSparseProjectionSchema,);
        validate_finite(self.threshold)?;
        validate_finite(self.output_gain)?;
        for input in &self.inputs {
            validate_finite(input.weight)?;
        }
        Ok(())
    }
    fn validate_for_shape(&self, activations: usize, accumulators: usize) -> ContractResult<()> {
        self.validate_metadata()?;
        crate::reject_if(
            self.target as usize >= accumulators || self.inputs.iter().any(|i| i.source as usize >= activations),
            InvalidSparseProjectionSchema,
        )
    }
}

validated_record! {
    strict
    #[derive(Debug, Clone, Default, PartialEq, Serialize)]
    pub struct DendriticBranchSet {
        branches: Vec<DendriticBranch>,
    } => validate_decoded
}

impl DendriticBranchSet {
    pub fn new(branches: Vec<DendriticBranch>) -> ContractResult<Self> {
        Self::bounded(branches, MAX_DENDRITIC_BRANCHES)
    }
    fn validate_decoded(&self) -> ContractResult<()> {
        bail_if!(!self.branches.is_sorted_by_key(|b| b.target), InvalidSparseProjectionSchema);
        Self::validate_sorted(&self.branches, MAX_DENDRITIC_BRANCHES)
    }
    fn validate_sorted(branches: &[DendriticBranch], limit: usize) -> ContractResult<()> {
        bail_if!(branches.len() > limit, InvalidSparseProjectionSchema);
        let (mut prev, mut count) = (None, 0_usize);
        for branch in branches {
            branch.validate_metadata()?;
            count = if prev == Some(branch.target) {
                count + 1
            } else {
                prev = Some(branch.target);
                1
            };
            bail_if!(count > MAX_DENDRITIC_BRANCHES_PER_NEURON, InvalidSparseProjectionSchema);
        }
        Ok(())
    }
    fn bounded(mut branches: Vec<DendriticBranch>, limit: usize) -> ContractResult<Self> {
        branches.sort_by_key(|b| b.target);
        Self::validate_sorted(&branches, limit)?;
        Ok(Self { branches })
    }
    slice_getters! { branches: &[DendriticBranch] }
    pub fn validate_for_neuron_count(&self, neuron_count: u32) -> ContractResult<()> {
        let bad = InvalidSparseProjectionSchema;
        bail_if!(self.branches.len() > max_dendritic_branches(neuron_count), bad);
        let n = usize::try_from(neuron_count).map_err(|_| bad)?;
        bail_if!(n == 0, bad);
        self.branches.iter().try_for_each(|b| b.validate_for_shape(n, n))
    }
    pub fn is_empty(&self) -> bool {
        self.branches.is_empty()
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DendriticWorkReceipt {
    pub branches_evaluated: u32,
    pub inputs_evaluated: u32,
    pub gated_branches: u32,
    pub work_units: u32,
}

pub fn apply_dendritic_conjunctions(
    activations: &[f32],
    accumulators: &mut [f32],
    branches: &DendriticBranchSet,
) -> ContractResult<DendriticWorkReceipt> {
    apply_dendritic_conjunctions_with_policy(activations, accumulators, branches, false)
}

pub fn apply_dendritic_conjunctions_with_policy(
    activations: &[f32],
    accumulators: &mut [f32],
    branches: &DendriticBranchSet,
    gated_only_atp: bool,
) -> ContractResult<DendriticWorkReceipt> {
    let mut receipt = DendriticWorkReceipt::default();
    for branch in branches.branches() {
        branch.validate_for_shape(activations.len(), accumulators.len())?;
        let mut weighted_sum = 0.0;
        let mut branch_inputs = 0_u32;
        for input in &branch.inputs {
            let activation = validate_finite(activations[input.source as usize])?;
            let weighted_input = validate_finite(activation * input.weight)?;
            weighted_sum = validate_finite(weighted_sum + weighted_input)?;
            branch_inputs = branch_inputs.saturating_add(1);
        }
        let excess = (weighted_sum - branch.threshold).max(0.0);
        let branch_output = validate_finite(excess.tanh() * branch.output_gain)?;
        if excess > 0.0 {
            receipt.gated_branches = receipt.gated_branches.saturating_add(1);
        }
        if !gated_only_atp || excess > 0.0 {
            receipt.branches_evaluated = receipt.branches_evaluated.saturating_add(1);
            receipt.inputs_evaluated = receipt.inputs_evaluated.saturating_add(branch_inputs);
        }
        let target = branch.target as usize;
        accumulators[target] = validate_finite(accumulators[target] + branch_output)?;
    }
    receipt.work_units = receipt.branches_evaluated.saturating_add(receipt.inputs_evaluated);
    Ok(receipt)
}

/// One address-stable sparse connection in a foundation or live topology.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparseNeuralEdge {
    pub source: u32,
    pub target: u32,
    #[serde(default)]
    pub route: u32,
    pub weight: f32,
}

pub fn validate_sparse_edges(neuron_count: u32, edges: &[SparseNeuralEdge]) -> ContractResult<()> {
    crate::reject_if(
        edges.len() > max_vnext_sparse_edges(neuron_count)
            || edges.iter().any(|e| {
                e.source >= neuron_count
                    || e.target >= neuron_count
                    || e.route > u16::MAX as u32
                    || !e.weight.is_finite()
            }),
        InvalidSparseProjectionSchema,
    )
}

/// Immutable neural wiring of an imported N2048 lineage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InheritedNeuralWiring {
    pub dendritic_branches: DendriticBranchSet,
    pub vnext_config: VNextNeuralConfig,
    pub vnext_sparse_edges: Vec<SparseNeuralEdge>,
}

impl InheritedNeuralWiring {
    pub fn validate(&self, class: crate::BrainClassId, capacity: u16) -> ContractResult<()> {
        let count = match class {
            crate::BrainCapacityClass::N2048_ID => 2048,
            _ => return Err(InvalidSparseProjectionSchema),
        };
        bail_if!(self.dendritic_branches.branches().len() > usize::from(capacity), InvalidSparseProjectionSchema,);
        self.dendritic_branches.validate_for_neuron_count(count)?;
        self.vnext_config.validate_for_neuron_count(count)?;
        validate_sparse_edges(count, &self.vnext_sparse_edges)
    }
    pub(crate) fn write_canonical(&self, d: &mut crate::CanonicalDigestBuilder) -> ContractResult<()> {
        d.write_utf8("alife.inherited-neural-wiring.v1");
        let c = self.vnext_config;
        d.write_u32(c.flags_u32(!self.vnext_sparse_edges.is_empty()));
        d.write_u8(c.max_ponder_microsteps);
        d.write_u32s(&[c.kv_write_gate_neuron, c.kv_reset_gate_neuron]);
        d.write_f32s(&c.scalar_params())?;
        d.write_u32(self.dendritic_branches.branches().len() as u32);
        for b in self.dendritic_branches.branches() {
            d.write_u32(b.target);
            d.write_f32s(&[b.threshold, b.output_gain])?;
            d.write_u32(b.inputs.len() as u32);
            for i in &b.inputs {
                d.write_u32(i.source);
                d.write_f32(i.weight)?;
            }
        }
        d.write_u32(self.vnext_sparse_edges.len() as u32);
        for e in &self.vnext_sparse_edges {
            d.write_u32s(&[e.source, e.target, e.route]);
            d.write_f32(e.weight)?;
        }
        Ok(())
    }
}

pub(crate) mod option_arc_wiring_serde {
    use super::InheritedNeuralWiring;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;

    pub(crate) fn serialize<S: Serializer>(v: &Option<Arc<InheritedNeuralWiring>>, s: S) -> Result<S::Ok, S::Error> {
        v.as_deref().serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Arc<InheritedNeuralWiring>>, D::Error> {
        Option::<InheritedNeuralWiring>::deserialize(d).map(|opt| opt.map(Arc::new))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain_class::{BrainClassSpec, BrainScaleTier};
    use crate::neural::{finalize_cpu_activations, CpuNeuralState, NeuralActivationConfig};

    #[test]
    fn joint_inputs_gate_a_branch_and_change_final_neuron_output() {
        let branches = DendriticBranchSet::new(vec![DendriticBranch::new(
            0,
            1.0,
            1.0,
            vec![DendriticInputRef::new(1, 1.0).unwrap(), DendriticInputRef::new(2, 1.0).unwrap()],
        )
        .unwrap()])
        .unwrap();
        let mut one = vec![0.0];
        assert_eq!(apply_dendritic_conjunctions(&[0.0, 0.6, 0.0], &mut one, &branches).unwrap().gated_branches, 0);
        assert_eq!(one[0], 0.0);
        let mut joint = vec![0.0];
        assert_eq!(apply_dendritic_conjunctions(&[0.0, 0.6, 0.6], &mut joint, &branches).unwrap().gated_branches, 1);
        assert!(joint[0] > 0.0);
        let mut state = CpuNeuralState::for_brain_class(&BrainClassSpec::for_tier(BrainScaleTier::Nano512)).unwrap();
        state.activations[1] = 0.6;
        state.activations[2] = 0.6;
        state.dendritic_branches = branches;
        assert_eq!(
            finalize_cpu_activations(&mut state, NeuralActivationConfig::reference())
                .unwrap()
                .dendritic_work
                .gated_branches,
            1
        );
        assert!(state.activations[0] > 0.0);
    }

    #[test]
    fn deserialization_rejects_branch_sets_that_bypass_constructor_bounds() {
        let malformed = serde_json::json!({
            "branches": [{ "target": 0, "threshold": 0.0, "output_gain": 1.0, "inputs": [] }]
        });
        assert!(serde_json::from_value::<DendriticBranchSet>(malformed).is_err());
    }
}
