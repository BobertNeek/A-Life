use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use std::ops::Range;

use crate::{validate_finite, ScaffoldContractError};

pub const MAX_DENDRITIC_INPUTS: usize = 32;
pub const MAX_DENDRITIC_BRANCHES: usize = 4096;
pub const MAX_DENDRITIC_BRANCHES_PER_NEURON: usize = 16;
pub const MAX_VNEXT_SPARSE_EDGES: usize = 1024;

/// The unqualified limits are part of the existing production ABI. Only the
/// frozen research layout gets the extra storage, including during restore.
pub const fn max_dendritic_branches(neuron_count: u32) -> usize {
    if neuron_count == crate::N4096ResearchLayoutV1::NEURON_COUNT {
        2 * MAX_DENDRITIC_BRANCHES
    } else {
        MAX_DENDRITIC_BRANCHES
    }
}

pub const fn max_vnext_sparse_edges(neuron_count: u32) -> usize {
    if neuron_count == crate::N4096ResearchLayoutV1::NEURON_COUNT {
        2 * MAX_VNEXT_SPARSE_EDGES
    } else {
        MAX_VNEXT_SPARSE_EDGES
    }
}

pub const VNEXT_KV_DIM: usize = 16;
pub const VNEXT_KV_LEN: usize = VNEXT_KV_DIM * VNEXT_KV_DIM;
pub const VNEXT_MAX_MICROSTEPS: u8 = 8;

/// Opt-in vNext neural substrate configuration.
///
/// Defaults to all features disabled so existing R44..R57 checkpoints load and
/// execute bit-identically with zero schema migration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VNextNeuralConfig {
    /// Charge dendritic cognitive work only for active/gated branches (`excess > 0.0`).
    pub gated_only_dendritic_atp: bool,
    /// Adaptive cue-gated ponder ceiling (`4` = legacy fixed, `5..=8` = ponder).
    pub max_ponder_microsteps: u8,
    /// Reconsider the top two candidates via consequence rollout only when
    /// their logit gap is below this margin. Zero retains unconditional rollout.
    /// The logits become available after pre-decision recurrent microsteps.
    pub ponder_conflict_margin: f32,
    /// Enable silent pre-vocal inner-speech recurrence on internal microsteps `1..microsteps-1`.
    pub silent_inner_speech: bool,
    /// Gain scaling silent inner-speech drive from SocialCommunication into executive queries.
    pub inner_speech_gain: f32,
    /// Enable 16x16 fast-weight KV scratchpad in WorkingContextExecutive.
    pub kv_scratchpad_enabled: bool,
    /// Per-tick retention decay for KV scratchpad entries in `[0.0, 1.0]`.
    pub kv_decay: f32,
    /// Outer-product write gain when `act[kv_write_gate_neuron] > 0.25`.
    pub kv_write_gain: f32,
    /// Query readout gain into WorkingContextExecutive readout bank (`1664..1679`).
    pub kv_read_gain: f32,
    /// Neuron index whose activation (`> 0.25`) gates KV outer-product writes.
    pub kv_write_gate_neuron: u32,
    /// Neuron index whose activation (`> 0.5`) resets the KV scratchpad to zero.
    pub kv_reset_gate_neuron: u32,
    /// Enable top-2 candidate consequence rollout via TemporalPredictive before selection.
    pub consequence_rollout_enabled: bool,
    /// Residual scale applied to `(pred_valence - pred_pain - pred_blocked)` for top-2 candidates.
    pub consequence_rollout_gain: f32,
    /// Enable shift-invariant semantic role summary pooling into FlexibleReserve `2016..2047`.
    pub semantic_role_summary_enabled: bool,
    /// Gain scaling semantic role summary features written into `2016..2047` when tokens are heard.
    pub semantic_role_gain: f32,
    /// Enable thresholded vocal-to-executive lexical mirror & vocal-gated reverse recall.
    pub lexical_mirror_enabled: bool,
    /// Gain scaling thresholded lexical mirror echo during internal ponder microsteps.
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
    /// Pre-decision cues are available on both hosts before the neural dispatch.
    /// The activity policy may still lower this request when resources are scarce.
    pub fn requested_ponder_microsteps(&self, frame: &crate::PerceptionFrame) -> Option<u8> {
        let drives = &frame.homeostasis().drives;
        let sensory = frame.sensory();
        (self.max_ponder_microsteps > 4
            && (drives.pain > 0.05
                || drives.fear > 0.25
                || sensory.language_context.heard_tokens.iter().any(Option::is_some)
                || sensory.channels.tactile_contact[7] > 0.05))
            .then_some(self.max_ponder_microsteps)
    }

    pub const FLAG_GATED_ONLY_DENDRITIC_ATP: u32 = 1 << 0;
    pub const FLAG_SILENT_INNER_SPEECH: u32 = 1 << 1;
    pub const FLAG_KV_SCRATCHPAD: u32 = 1 << 2;
    pub const FLAG_CONSEQUENCE_ROLLOUT: u32 = 1 << 3;
    pub const FLAG_SPARSE_EDGES: u32 = 1 << 4;
    pub const FLAG_SEMANTIC_ROLE_SUMMARY: u32 = 1 << 5;
    pub const FLAG_LEXICAL_MIRROR: u32 = 1 << 6;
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
        let mut flags = 0_u32;
        if self.gated_only_dendritic_atp {
            flags |= Self::FLAG_GATED_ONLY_DENDRITIC_ATP;
        }
        if self.silent_inner_speech {
            flags |= Self::FLAG_SILENT_INNER_SPEECH;
        }
        if self.kv_scratchpad_enabled {
            flags |= Self::FLAG_KV_SCRATCHPAD;
        }
        if self.consequence_rollout_enabled {
            flags |= Self::FLAG_CONSEQUENCE_ROLLOUT;
        }
        if has_sparse_edges {
            flags |= Self::FLAG_SPARSE_EDGES;
        }
        if self.semantic_role_summary_enabled {
            flags |= Self::FLAG_SEMANTIC_ROLE_SUMMARY;
        }
        if self.lexical_mirror_enabled {
            flags |= Self::FLAG_LEXICAL_MIRROR;
        }
        flags
    }
    pub fn validate_for_neuron_count(&self, neuron_count: u32) -> Result<(), ScaffoldContractError> {
        if !(4..=VNEXT_MAX_MICROSTEPS).contains(&self.max_ponder_microsteps) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        for v in [
            self.ponder_conflict_margin,
            self.inner_speech_gain,
            self.kv_decay,
            self.kv_write_gain,
            self.kv_read_gain,
            self.consequence_rollout_gain,
            self.semantic_role_gain,
            self.lexical_mirror_gain,
        ] {
            validate_finite(v)?;
        }
        if self.ponder_conflict_margin < 0.0 || !(0.0..=1.0).contains(&self.kv_decay) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if self.kv_scratchpad_enabled
            && (neuron_count <= 1680
                || self.kv_write_gate_neuron >= neuron_count
                || self.kv_reset_gate_neuron >= neuron_count)
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if self.silent_inner_speech && neuron_count <= 1648 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if self.consequence_rollout_enabled && neuron_count <= 968 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if self.semantic_role_summary_enabled && neuron_count < 2048 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if self.lexical_mirror_enabled && neuron_count < 1872 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DendriticInputRef {
    pub source: u32,
    pub weight: f32,
}

impl DendriticInputRef {
    pub fn new(source: u32, weight: f32) -> Result<Self, ScaffoldContractError> {
        validate_finite(weight)?;
        Ok(Self { source, weight })
    }
}

impl<'de> Deserialize<'de> for DendriticInputRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            source: u32,
            weight: f32,
        }
        let wire = Wire::deserialize(deserializer)?;
        Self::new(wire.source, wire.weight).map_err(D::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DendriticBranch {
    pub target: u32,
    pub threshold: f32,
    pub output_gain: f32,
    pub inputs: Vec<DendriticInputRef>,
}

impl<'de> Deserialize<'de> for DendriticBranch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            target: u32,
            threshold: f32,
            output_gain: f32,
            inputs: Vec<DendriticInputRef>,
        }
        let wire = Wire::deserialize(deserializer)?;
        Self::new(wire.target, wire.threshold, wire.output_gain, wire.inputs).map_err(D::Error::custom)
    }
}

impl DendriticBranch {
    pub fn new(
        target: u32,
        threshold: f32,
        output_gain: f32,
        inputs: Vec<DendriticInputRef>,
    ) -> Result<Self, ScaffoldContractError> {
        let branch = Self { target, threshold, output_gain, inputs };
        branch.validate_metadata()?;
        Ok(branch)
    }
    fn validate_metadata(&self) -> Result<(), ScaffoldContractError> {
        if self.inputs.is_empty() || self.inputs.len() > MAX_DENDRITIC_INPUTS {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        validate_finite(self.threshold)?;
        validate_finite(self.output_gain)?;
        for input in &self.inputs {
            validate_finite(input.weight)?;
        }
        Ok(())
    }
    fn validate_for_shape(
        &self,
        activation_count: usize,
        accumulator_count: usize,
    ) -> Result<(), ScaffoldContractError> {
        self.validate_metadata()?;
        if self.target as usize >= accumulator_count {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        if self.inputs.iter().any(|input| input.source as usize >= activation_count) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct DendriticBranchSet {
    branches: Vec<DendriticBranch>,
}

impl<'de> Deserialize<'de> for DendriticBranchSet {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            branches: Vec<DendriticBranch>,
        }
        let wire = Wire::deserialize(deserializer)?;
        // The v1 wire record has no class tag. Bound it by the largest
        // supported shape here, and by its owner at the validation boundary.
        if !wire.branches.is_sorted_by_key(|branch| branch.target) {
            return Err(D::Error::custom("dendritic branches are not canonical"));
        }
        Self::bounded(wire.branches, max_dendritic_branches(crate::N4096ResearchLayoutV1::NEURON_COUNT))
            .map_err(D::Error::custom)
    }
}

impl DendriticBranchSet {
    pub fn new(branches: Vec<DendriticBranch>) -> Result<Self, ScaffoldContractError> {
        Self::bounded(branches, MAX_DENDRITIC_BRANCHES)
    }

    pub fn new_for_neuron_count(
        neuron_count: u32,
        branches: Vec<DendriticBranch>,
    ) -> Result<Self, ScaffoldContractError> {
        let set = Self::bounded(branches, max_dendritic_branches(neuron_count))?;
        set.validate_for_neuron_count(neuron_count)?;
        Ok(set)
    }

    fn bounded(mut branches: Vec<DendriticBranch>, limit: usize) -> Result<Self, ScaffoldContractError> {
        if branches.len() > limit {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        branches.sort_by_key(|branch| branch.target);
        let mut previous_target = None;
        let mut branches_for_target = 0;
        for branch in &branches {
            branch.validate_metadata()?;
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
        Ok(Self { branches })
    }
    pub fn branches(&self) -> &[DendriticBranch] {
        &self.branches
    }
    pub fn validate_for_neuron_count(&self, neuron_count: u32) -> Result<(), ScaffoldContractError> {
        if self.branches.len() > max_dendritic_branches(neuron_count) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        let neuron_count =
            usize::try_from(neuron_count).map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        if neuron_count == 0 {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        for branch in &self.branches {
            branch.validate_for_shape(neuron_count, neuron_count)?;
        }
        Ok(())
    }

    /// Returns the stable branch span for one target without adding derived
    /// offsets to the serialized logical checkpoint state.
    pub fn target_span(&self, target: u32) -> Range<usize> {
        let start = self.branches.partition_point(|branch| branch.target < target);
        let end = self.branches[start..].partition_point(|branch| branch.target == target) + start;
        start..end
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
) -> Result<DendriticWorkReceipt, ScaffoldContractError> {
    apply_dendritic_conjunctions_with_policy(activations, accumulators, branches, false)
}

pub fn apply_dendritic_conjunctions_with_policy(
    activations: &[f32],
    accumulators: &mut [f32],
    branches: &DendriticBranchSet,
    gated_only_atp: bool,
) -> Result<DendriticWorkReceipt, ScaffoldContractError> {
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
        let mut one_input_accumulators = vec![0.0];
        let one_input_receipt =
            apply_dendritic_conjunctions(&[0.0, 0.6, 0.0], &mut one_input_accumulators, &branches).unwrap();
        assert_eq!(one_input_receipt.gated_branches, 0);
        assert_eq!(one_input_accumulators[0], 0.0);
        let mut joint_accumulators = vec![0.0];
        let joint_receipt = apply_dendritic_conjunctions(&[0.0, 0.6, 0.6], &mut joint_accumulators, &branches).unwrap();
        assert_eq!(joint_receipt.gated_branches, 1);
        assert!(joint_accumulators[0] > 0.0);
        let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
        let mut state = CpuNeuralState::for_brain_class(&spec).unwrap();
        state.activations[1] = 0.6;
        state.activations[2] = 0.6;
        state.dendritic_branches = branches;
        let report = finalize_cpu_activations(&mut state, NeuralActivationConfig::reference()).unwrap();
        assert_eq!(report.dendritic_work.gated_branches, 1);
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

/// One address-stable sparse connection in a foundation or live topology.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparseNeuralEdge {
    pub source: u32,
    pub target: u32,
    #[serde(default)]
    pub route: u32,
    pub weight: f32,
}

pub fn validate_sparse_edges(neuron_count: u32, edges: &[SparseNeuralEdge]) -> Result<(), ScaffoldContractError> {
    if edges.len() > max_vnext_sparse_edges(neuron_count)
        || edges.iter().any(|e| {
            e.source >= neuron_count || e.target >= neuron_count || e.route > u16::MAX as u32 || !e.weight.is_finite()
        })
    {
        return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
    }
    Ok(())
}

/// Immutable neural wiring of an imported N2048 lineage. Only the initial
/// template is inheritable. Experience, KV, structural edits and the expanded
/// result of regional expression are absent by construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InheritedNeuralWiring {
    pub dendritic_branches: DendriticBranchSet,
    pub vnext_config: VNextNeuralConfig,
    pub vnext_sparse_edges: Vec<SparseNeuralEdge>,
}

impl InheritedNeuralWiring {
    pub fn validate(&self, class: crate::BrainClassId, capacity: u16) -> Result<(), ScaffoldContractError> {
        let count = match class {
            crate::BrainCapacityClass::N2048_ID => 2048,
            crate::BrainCapacityClass::N4096_RESEARCH_ID => crate::N4096ResearchLayoutV1::NEURON_COUNT,
            _ => return Err(ScaffoldContractError::InvalidSparseProjectionSchema),
        };
        if self.dendritic_branches.branches().len() > usize::from(capacity) {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        self.dendritic_branches.validate_for_neuron_count(count)?;
        self.vnext_config.validate_for_neuron_count(count)?;
        validate_sparse_edges(count, &self.vnext_sparse_edges)
    }

    pub(crate) fn write_canonical(&self, d: &mut crate::CanonicalDigestBuilder) -> Result<(), ScaffoldContractError> {
        d.write_utf8("alife.inherited-neural-wiring.v1");
        let c = self.vnext_config;
        d.write_u32(c.flags_u32(!self.vnext_sparse_edges.is_empty()));
        d.write_u8(c.max_ponder_microsteps);
        d.write_u32(c.kv_write_gate_neuron);
        d.write_u32(c.kv_reset_gate_neuron);
        for n in [
            c.ponder_conflict_margin,
            c.inner_speech_gain,
            c.kv_decay,
            c.kv_write_gain,
            c.kv_read_gain,
            c.consequence_rollout_gain,
            c.semantic_role_gain,
            c.lexical_mirror_gain,
        ] {
            d.write_f32(n)?;
        }
        d.write_u32(self.dendritic_branches.branches().len() as u32);
        for b in self.dendritic_branches.branches() {
            d.write_u32(b.target);
            d.write_f32(b.threshold)?;
            d.write_f32(b.output_gain)?;
            d.write_u32(b.inputs.len() as u32);
            for i in &b.inputs {
                d.write_u32(i.source);
                d.write_f32(i.weight)?;
            }
        }
        d.write_u32(self.vnext_sparse_edges.len() as u32);
        for e in &self.vnext_sparse_edges {
            d.write_u32(e.source);
            d.write_u32(e.target);
            d.write_u32(e.route);
            d.write_f32(e.weight)?;
        }
        Ok(())
    }
}

pub(crate) mod option_arc_wiring_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::InheritedNeuralWiring;

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<Arc<InheritedNeuralWiring>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.as_deref().serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Arc<InheritedNeuralWiring>>, D::Error> {
        Option::<InheritedNeuralWiring>::deserialize(deserializer).map(|opt| opt.map(Arc::new))
    }
}
