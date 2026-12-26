//! Offline-only foundation-training inputs and receipts.

use alife_core::{
    BrainPhenotype, CandidateActionFamily, CompiledSynapseKind, ScaffoldContractError, VNextNeuralConfig,
};

/// Shared neural, synapse and critic layout. Callers separately validate the
/// sensory mapping, asset binding and learned weights allowed by the operation.
pub fn same_training_coordinates(previous: &BrainPhenotype, next: &BrainPhenotype) -> bool {
    previous.schema_version() == next.schema_version()
        && previous.brain_class_id() == next.brain_class_id()
        && previous.neuron_count() == next.neuron_count()
        && previous.microstep_count() == next.microstep_count()
        && previous.lobe_layout() == next.lobe_layout()
        && previous.language_codebook() == next.language_codebook()
        && previous.cognitive_architecture() == next.cognitive_architecture()
        && previous.projections() == next.projections()
        && previous.neuron_dynamics() == next.neuron_dynamics()
        && previous.candidate_decoder() == next.candidate_decoder()
        && previous.speech_decoder() == next.speech_decoder()
        && previous.memory_decoder() == next.memory_decoder()
        && previous.cognitive_decoder() == next.cognitive_decoder()
        && previous.cognitive_channel_plan() == next.cognitive_channel_plan()
        && previous.plasticity_receptors() == next.plasticity_receptors()
        && previous.replay_capture_plan() == next.replay_capture_plan()
        && previous.sleep_consolidation_plan() == next.sleep_consolidation_plan()
        && previous.plasticity_plan_digest() == next.plasticity_plan_digest()
        && previous.persistent_address_map() == next.persistent_address_map()
        && previous.route_abi_digest() == next.route_abi_digest()
        && previous.plasticity_abi_digest() == next.plasticity_abi_digest()
        && previous.budgets() == next.budgets()
        && previous.synapses().len() == next.synapses().len()
        && previous.synapses().iter().zip(next.synapses()).all(|(a, b)| {
            a.source() == b.source()
                && a.target() == b.target()
                && a.alpha().to_bits() == b.alpha().to_bits()
                && a.route_index() == b.route_index()
                && a.receptor_index() == b.receptor_index()
                && a.kind() == b.kind()
        })
}

pub const MAX_TRAINING_SEQUENCE_TICKS: usize = 2048;
pub(crate) const CANDIDATE_RECORD_WORDS: usize = 64;

pub fn replay_speech_loss_scales(targets: &[Option<ReplaySpeechTarget>]) -> [f32; 2] {
    let mut mass = [0.0_f32; 2];
    for t in targets.iter().flatten() {
        mass[usize::from(t.token.is_none())] += t.weight * t.len() as f32;
    }
    let classes = mass.iter().filter(|m| **m > 0.0).count().max(1) as f32;
    [0, 1].map(|c| if mass[c] > 0.0 { 1.0 / (classes * mass[c] * if c == 0 { 18.0 } else { 2.0 }) } else { 0.0 })
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReplaySpeechPayloadDiagnostics {
    pub positive_loss: f64,
    pub silence_loss: f64,
    pub positive_label_rows: usize,
    pub silence_label_rows: usize,
    pub positive_token_steps: usize,
}

pub fn replay_speech_payload_diagnostics(
    logits: &[f32],
    targets: &[Option<ReplaySpeechTarget>],
) -> Result<ReplaySpeechPayloadDiagnostics, crate::TrainingError> {
    if logits.len() != targets.len().saturating_mul(192) {
        return Err(crate::TrainingError::MalformedReadback);
    }
    for t in targets.iter().flatten() {
        t.validate()?;
    }
    let scales = replay_speech_loss_scales(targets);
    let mut result = ReplaySpeechPayloadDiagnostics::default();
    for (tick, target) in targets.iter().enumerate() {
        let Some(t) = target else { continue };
        let silence = t.token.is_none();
        if silence {
            result.silence_label_rows += 1;
        } else {
            result.positive_label_rows += 1;
            result.positive_token_steps += t.len();
        }
        for step in 0..t.len() {
            for (out, exp) in t.step_logits(step).into_iter().enumerate() {
                let w = t.output_weight(out) * scales[usize::from(silence)];
                if w == 0.0 {
                    continue;
                }
                let err = f64::from(logits[(tick * 6 + step) * 32 + out] - exp);
                let loss = f64::from(w) * err * err;
                if !loss.is_finite() {
                    return Err(crate::TrainingError::MalformedReadback);
                }
                if silence {
                    result.silence_loss += loss;
                } else {
                    result.positive_loss += loss;
                }
            }
        }
    }
    Ok(result)
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct ReplaySpeechTarget {
    pub token: Option<u16>,
    #[serde(default)]
    pub continuation: [u16; 5],
    pub act: alife_core::SpeechActKind,
    pub weight: f32,
}

impl ReplaySpeechTarget {
    pub fn validate(self) -> Result<(), ScaffoldContractError> {
        if self.token.is_some_and(|t| t == 0 || t >= 256)
            || self.continuation.iter().any(|&t| t >= 256)
            || (self.token.is_none() && self.continuation != [0; 5])
            || self.continuation.windows(2).any(|p| p[0] == 0 && p[1] != 0)
            || !self.weight.is_finite()
            || self.weight <= 0.0
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
    pub fn logits(self) -> [f32; 32] {
        self.step_logits(0)
    }
    pub fn len(self) -> usize {
        if self.token.is_none() {
            1
        } else {
            1 + self.continuation.iter().take_while(|&&v| v != 0).count()
        }
    }
    pub const fn is_empty(self) -> bool {
        false
    }
    pub fn step_logits(self, step: usize) -> [f32; 32] {
        let mut logits = [0.0; 32];
        let token = if step == 0 { self.token } else { self.continuation.get(step - 1).copied().filter(|&v| v != 0) };
        let Some(token) = token else {
            logits[16] = -0.8;
            logits[17] = 0.8;
            return logits;
        };
        logits[..8].fill(-0.8);
        logits[self.act.raw() as usize] = 0.8;
        for bit in 0..8 {
            logits[8 + bit] = if token & (1 << bit) != 0 { 0.8 } else { -0.8 };
        }
        logits[16] = 0.8;
        logits[17] = if step + 1 == self.len() { 0.8 } else { -0.8 };
        logits
    }
    pub fn output_weight(self, output: usize) -> f32 {
        if (self.token.is_none() && !matches!(output, 16 | 17)) || output >= 18 {
            0.0
        } else {
            self.weight
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainingInitialState {
    pub activations: Vec<f32>,
    pub activity_ema: Vec<f32>,
    pub metabolic_load: Vec<f32>,
    pub dendrites: alife_core::DendriticBranchSet,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainingReplayCandidate {
    pub memory_readout: Option<Box<crate::FrozenMemoryReadoutTermV1>>,
    pub family: CandidateActionFamily,
    pub decoder_inputs: [f32; 54],
    pub innate_bias: f32,
}

pub(crate) mod decoder_input_array {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(v: &[f32; 54], s: S) -> Result<S::Ok, S::Error> {
        v.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; 54], D::Error> {
        Vec::<f32>::deserialize(d)?
            .try_into()
            .map_err(|v: Vec<f32>| serde::de::Error::invalid_length(v.len(), &"exactly 54 decoder inputs"))
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainingReplayTick {
    pub encoded_inputs: Vec<f32>,
    pub projection_gain: f32,
    pub local_threshold_shift: f32,
    pub microstep_count: u32,
    pub enabled_routes: Vec<bool>,
    pub effective_weight_offsets: Vec<f32>,
    pub structural_synapses: Vec<TrainingFrozenSynapse>,
    pub candidates: Vec<TrainingReplayCandidate>,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainingFrozenSynapse {
    pub source: u32,
    pub target: u32,
    pub route: u32,
    pub cadence: u32,
    pub effective_weight: f32,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainingSequence {
    pub phenotype_hash: alife_core::PhenotypeHash,
    pub initial: TrainingInitialState,
    pub ticks: Vec<TrainingReplayTick>,
    pub burn_in_ticks: usize,
    pub memory_candidate_gain: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainingReplayEvaluation {
    pub candidate_logits: Vec<Vec<f32>>,
    pub final_activations: Vec<Vec<f32>>,
    pub final_activity_ema: Vec<Vec<f32>>,
    pub final_metabolic_load: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainingGradientProbe {
    pub objective: f64,
    pub gradients: Vec<f32>,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VNextReplayContext {
    pub config: VNextNeuralConfig,
    #[serde(default)]
    pub sparse_edges: Vec<(u32, u32, f32)>,
    #[serde(default)]
    pub initial_kv_scratchpad: Vec<f32>,
}

impl VNextReplayContext {
    pub fn has_active_features(&self) -> bool {
        self.config.is_enabled() || !self.sparse_edges.is_empty()
    }
    pub fn flags_u32(&self) -> u32 {
        self.config.flags_u32(!self.sparse_edges.is_empty())
    }
    pub fn effective_microsteps(&self, p: &BrainPhenotype) -> u8 {
        p.microstep_count().max(self.config.max_ponder_microsteps)
    }

    pub fn validate_for(&self, phenotype: &BrainPhenotype) -> Result<(), ScaffoldContractError> {
        let n = phenotype.neuron_count();
        self.config.validate_for_neuron_count(n)?;
        if self.sparse_edges.len() > alife_core::dendritic::max_vnext_sparse_edges(n)
            || self.sparse_edges.iter().any(|&(s, t, w)| s >= n || t >= n || !w.is_finite())
            || (!self.initial_kv_scratchpad.is_empty()
                && (self.initial_kv_scratchpad.len() != alife_core::VNEXT_KV_LEN
                    || self.initial_kv_scratchpad.iter().any(|v| !v.is_finite())))
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(())
    }
}

impl TrainingSequence {
    pub fn validate_for(&self, phenotype: &BrainPhenotype) -> Result<(), ScaffoldContractError> {
        self.validate_for_vnext(phenotype, None)
    }

    pub fn validate_for_vnext(
        &self,
        p: &BrainPhenotype,
        vnext: Option<&VNextReplayContext>,
    ) -> Result<(), ScaffoldContractError> {
        if let Some(ctx) = vnext {
            ctx.validate_for(p)?;
        }
        let max_steps = vnext.map_or(u32::from(p.microstep_count()), |c| u32::from(c.effective_microsteps(p)));
        let n = p.neuron_count() as usize;
        let finite = |xs: &[f32]| xs.iter().all(|x| x.is_finite());
        if self.ticks.is_empty()
            || self.ticks.len() > MAX_TRAINING_SEQUENCE_TICKS
            || self.phenotype_hash != p.phenotype_hash()
            || self.burn_in_ticks >= self.ticks.len()
            || self.initial.activations.len() != n
            || self.initial.activity_ema.len() != n
            || self.initial.metabolic_load.len() != n
            || !finite(&self.initial.activations)
            || !self
                .initial
                .activity_ema
                .iter()
                .chain(&self.initial.metabolic_load)
                .all(|x| x.is_finite() && (0.0..=1.0).contains(x))
            || !self.memory_candidate_gain.is_finite()
            || self.memory_candidate_gain < 0.0
            || self.memory_candidate_gain
                != p.candidate_decoder().memory_channel().map_or(0.0, |m| m.max_candidate_gain())
            || p.projections().iter().any(|pr| pr.delay_microsteps() != 0)
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        self.initial.dendrites.validate_for_neuron_count(p.neuron_count())?;
        for tick in &self.ticks {
            for (i, c) in tick.candidates.iter().enumerate() {
                if let Some(b) = &c.memory_readout {
                    b.validate(i, &tick.candidates)?;
                }
            }
            if tick.encoded_inputs.len() != n
                || !finite(&tick.encoded_inputs)
                || !tick.projection_gain.is_finite()
                || !tick.local_threshold_shift.is_finite()
                || tick.microstep_count > max_steps
                || tick.enabled_routes.len() != p.projections().len()
                || tick.effective_weight_offsets.len() != p.synapses().len()
                || !finite(&tick.effective_weight_offsets)
                || tick.structural_synapses.len() > alife_core::MAX_STRUCTURAL_EDGES
                || tick.structural_synapses.iter().any(|e| {
                    e.source >= p.neuron_count()
                        || e.target >= p.neuron_count()
                        || e.route as usize >= p.projections().len()
                        || e.cadence != u32::from(p.projections()[e.route as usize].update_cadence().raw())
                        || !e.effective_weight.is_finite()
                })
                || tick.candidates.is_empty()
                || tick.candidates.len() > alife_core::MAX_ACTION_CANDIDATES
                || tick.candidates.iter().any(|c| !finite(&c.decoder_inputs) || !c.innate_bias.is_finite())
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdamWConfig {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    pub gradient_clip: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3.0e-4,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 1.0e-4,
            gradient_clip: 1.0,
        }
    }
}

impl AdamWConfig {
    pub fn validate(self) -> Result<(), ScaffoldContractError> {
        let ok = [self.learning_rate, self.beta1, self.beta2, self.epsilon, self.weight_decay, self.gradient_clip]
            .into_iter()
            .all(f32::is_finite)
            && self.learning_rate > 0.0
            && (0.0..1.0).contains(&self.beta1)
            && (0.0..1.0).contains(&self.beta2)
            && self.epsilon > 0.0
            && self.weight_decay >= 0.0
            && self.gradient_clip > 0.0;
        if ok {
            Ok(())
        } else {
            Err(ScaffoldContractError::PhenotypeCompile)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StageTrainableMask {
    words: Vec<u32>,
}

impl StageTrainableMask {
    pub fn from_synapse_indices(phenotype: &BrainPhenotype, indices: &[u32]) -> Result<Self, ScaffoldContractError> {
        if indices.is_empty() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let mut words = vec![0; phenotype.synapses().len()];
        for &idx in indices {
            let w = words.get_mut(idx as usize).ok_or(ScaffoldContractError::PhenotypeCompile)?;
            if *w != 0 {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            *w = 1;
        }
        Ok(Self { words })
    }

    pub fn all(p: &BrainPhenotype) -> Result<Self, ScaffoldContractError> {
        if p.synapses().is_empty() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(Self { words: vec![1; p.synapses().len()] })
    }

    fn select(
        p: &BrainPhenotype,
        trainable: impl Fn(usize, &alife_core::CompiledSynapse) -> bool,
    ) -> Result<Self, ScaffoldContractError> {
        let result = Self::permissions(p, trainable);
        result.validate_for(p)?;
        Ok(result)
    }

    fn permissions(p: &BrainPhenotype, trainable: impl Fn(usize, &alife_core::CompiledSynapse) -> bool) -> Self {
        let words =
            p.synapses().iter().enumerate().map(|(index, synapse)| u32::from(trainable(index, synapse))).collect();
        Self { words }
    }

    pub fn from_route_indices(p: &BrainPhenotype, routes: &[u16]) -> Result<Self, ScaffoldContractError> {
        Self::select(p, |_, s| routes.contains(&s.route_index()))
    }

    pub fn recurrent_only(p: &BrainPhenotype) -> Result<Self, ScaffoldContractError> {
        Self::select(p, |_, s| matches!(s.kind(), CompiledSynapseKind::Recurrent))
    }

    #[cfg(any(feature = "receipt-lineage", test))]
    pub fn from_framework_mask_json(p: &BrainPhenotype, mask_json: &str) -> Result<Self, ScaffoldContractError> {
        Self::from_framework_mask_json_with_options(p, mask_json, false)
    }

    #[cfg(any(feature = "receipt-lineage", test))]
    pub fn from_framework_mask_json_with_options(
        p: &BrainPhenotype,
        mask_json: &str,
        unlock_approach_steer: bool,
    ) -> Result<Self, ScaffoldContractError> {
        let mask = Self::framework_permissions(p, mask_json, unlock_approach_steer)?;
        mask.validate_for(p)?;
        Ok(mask)
    }

    /// Migration also needs to compare the policy of a fully frozen source.
    /// An actual optimizer stage still requires at least one trainable row.
    #[cfg(any(feature = "receipt-lineage", test))]
    pub(crate) fn framework_permissions(
        p: &BrainPhenotype,
        mask_json: &str,
        unlock_approach_steer: bool,
    ) -> Result<Self, ScaffoldContractError> {
        let doc: serde_json::Value =
            serde_json::from_str(mask_json).map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        if doc.get("schema").and_then(|v| v.as_str()) != Some("qualia.framework_mask.v1") {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        // Framework v1 implicitly freezes Idle, Other and the speech
        // source bank. The steering exception is also motor-relative.
        let motor = if p.brain_class_id() == alife_core::BrainCapacityClass::N4096_RESEARCH_ID {
            p.candidate_decoder().motor_start()
        } else {
            1728
        };
        let mut prot: std::collections::BTreeSet<u32> = (motor..motor + 16).chain(motor + 112..motor + 160).collect();
        let mut hard_motor = std::collections::BTreeSet::<u32>::new();
        if let Some(obj) = doc.get("protected_neurons").and_then(|v| v.as_object()) {
            if let Some(mp) = obj.get("motor_protected").and_then(|v| v.as_array()) {
                hard_motor.extend(mp.iter().filter_map(|v| v.as_u64()).map(|v| v as u32));
            }
            for arr in obj.values().filter_map(|v| v.as_array()) {
                prot.extend(arr.iter().filter_map(|v| v.as_u64()).map(|v| v as u32));
            }
        }
        if unlock_approach_steer {
            for offset in [48, 49, 50, 51, 54, 55, 60, 61] {
                let n = motor + offset;
                if !hard_motor.contains(&n) {
                    prot.remove(&n);
                }
            }
        }
        let locked: std::collections::BTreeSet<usize> = doc
            .get("protected_decoder_edits")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|i| i.get("index").and_then(|v| v.as_u64()))
            .map(|v| v as usize)
            .collect();
        Ok(Self::permissions(p, |i, s| {
            !locked.contains(&i)
                && match s.kind() {
                    CompiledSynapseKind::Recurrent => !prot.contains(&s.target()),
                    CompiledSynapseKind::Decoder(c) => {
                        c.head() != alife_core::DecoderHeadKind::SpeechPayload
                            && !prot.contains(&s.source())
                            && !prot.contains(&s.target())
                    }
                }
        }))
    }

    pub const fn len(&self) -> usize {
        self.words.len()
    }
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
    pub fn trainable_count(&self) -> usize {
        self.words.iter().filter(|&&w| w != 0).count()
    }
    pub fn is_trainable(&self, index: usize) -> bool {
        self.words.get(index).copied() == Some(1)
    }
    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn validate_for(&self, p: &BrainPhenotype) -> Result<(), ScaffoldContractError> {
        if self.words.len() == p.synapses().len() && self.words.contains(&1) && self.words.iter().all(|&w| w <= 1) {
            Ok(())
        } else {
            Err(ScaffoldContractError::PhenotypeCompile)
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationTrainerCheckpoint {
    pub schema_version: u32,
    pub phenotype_hash: alife_core::PhenotypeHash,
    pub source_foundation_digest: alife_core::Blake3Digest,
    pub optimizer_step: u32,
    pub config: AdamWConfig,
    pub stage_mask: StageTrainableMask,
    pub weights: Vec<f32>,
    pub first_moment: Vec<f32>,
    pub second_moment: Vec<f32>,
    pub update_ages: Vec<u32>,
}

impl FoundationTrainerCheckpoint {
    pub fn validate_for(
        &self,
        p: &BrainPhenotype,
        source_digest: alife_core::Blake3Digest,
    ) -> Result<(), ScaffoldContractError> {
        self.config.validate()?;
        self.stage_mask.validate_for(p)?;
        let n = p.synapses().len();
        if self.schema_version != 2
            || self.phenotype_hash != p.phenotype_hash()
            || self.source_foundation_digest != source_digest
            || self.weights.len() != n
            || self.first_moment.len() != n
            || self.second_moment.len() != n
            || self.update_ages.len() != n
            || self.update_ages.iter().any(|&age| age > self.optimizer_step)
            || self
                .update_ages
                .iter()
                .zip(&self.first_moment)
                .zip(&self.second_moment)
                .any(|((&age, &m), &v)| age == 0 && (m != 0.0 || v != 0.0))
            || self.weights.iter().chain(&self.first_moment).chain(&self.second_moment).any(|v| !v.is_finite())
            || self.second_moment.iter().any(|&v| v < 0.0)
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
}
