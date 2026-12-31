//! Training-only behavior-policy evidence. Neural logits and samples originate on GPU.
use alife_core::{ActionKind, ContractError, ContractResult, PerceptionFrame, PerceptionFrameDigest};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub(crate) const TRAINING_PAYLOAD_TAG: u32 = 0x8000_0000;
const ERR_EVIDENCE: ContractError = ContractError::InvalidDecisionEvidence;

/// Exact GPU state at an explicitly requested training boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTrainingStateSnapshot {
    pub handle: crate::GpuBrainHandle,
    pub tick: u64,
    pub logical_dispatch_generation: u64,
    pub active_activation_side: u8,
    pub active_weight_generation: u64,
    pub active_weight_bank: u8,
    pub phenotype: Arc<alife_core::BrainPhenotype>,
    pub brain_slot: crate::GpuBrainSlot,
    pub v11: crate::GpuV11Checkpoint,
    pub mutable_word_base: u32,
    pub mutable_words: Vec<u32>,
    pub structural_synapses: Vec<GpuTrainingStructuralSynapse>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuTrainingStructuralSynapse {
    pub slot_index: u32,
    pub source: u32,
    pub target: u32,
    pub route: u32,
    pub genetic_weight: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuTrainingSamplingConfig {
    pub seed: u32,
    pub counter: u32,
    pub temperature: f32,
    pub demonstrator: Option<GpuTrainingDemonstratorAction>,
}

impl GpuTrainingSamplingConfig {
    pub fn validate(self) -> ContractResult<()> {
        alife_core::reject_if(
            !self.temperature.is_finite()
                || self.temperature < 1.0e-4
                || self.demonstrator.is_some_and(|a| {
                    a.representative_index >= 32 || a.motor_indices.iter().any(|&i| i != u16::MAX && i >= 32)
                }),
            ERR_EVIDENCE,
        )
    }
}

/// Offline teacher intent only. The GPU still checks the dispatch's legal logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTrainingDemonstratorAction {
    pub representative_index: u16,
    pub motor_indices: [u16; 6],
}

impl GpuTrainingDemonstratorAction {
    pub(crate) fn validate_for_frame(self, frame: &PerceptionFrame, enabled_channels: u32) -> ContractResult<()> {
        let rep = frame.candidates().get(self.representative_index as usize).ok_or(ERR_EVIDENCE)?;
        let forced = slot(rep.kind).unwrap_or(4);
        for (ch, idx) in self.motor_indices.into_iter().enumerate() {
            if ch == forced {
                bail_if!(idx != self.representative_index, ERR_EVIDENCE);
            } else if idx != u16::MAX {
                let c = frame.candidates().get(idx as usize).ok_or(ERR_EVIDENCE)?;
                bail_if!(slot(c.kind) != Some(ch) || enabled_channels & (1 << ch) == 0, ERR_EVIDENCE);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuTrainingBehaviorKind {
    OnPolicy,
    Demonstrator,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuTrainingRolloutReceipt {
    pub organism_id: u64,
    pub tick: u64,
    pub dispatch_generation: u64,
    pub frame_digest: PerceptionFrameDigest,
    pub active_weight_generation: u64,
    pub sampling: GpuTrainingSamplingConfig,
    pub logits: Vec<f32>,
    pub decoder_inputs: Vec<f32>,
    pub decoder_input_stride: usize,
    pub representative_mask: u32,
    pub motor_masks: [u32; 6],
    pub forced_motor_slots: Vec<u8>,
    pub representative_index: u16,
    pub motor_indices: [u16; 6],
    pub factor_log_probabilities: [f32; 7],
    pub behavior: GpuTrainingBehaviorKind,
    pub joint_log_probability: Option<f32>,
    pub policy_joint_log_probability: f32,
}

fn behavior_probability(
    demonstrator: Option<GpuTrainingDemonstratorAction>,
    rep: u16,
    motor: [u16; 6],
    policy_log_prob: f32,
) -> ContractResult<(GpuTrainingBehaviorKind, Option<f32>)> {
    match demonstrator {
        Some(d) if d.representative_index == rep && d.motor_indices == motor => {
            Ok((GpuTrainingBehaviorKind::Demonstrator, None))
        }
        Some(_) => Err(ERR_EVIDENCE),
        None => Ok((GpuTrainingBehaviorKind::OnPolicy, Some(policy_log_prob))),
    }
}

fn slot(kind: ActionKind) -> Option<usize> {
    match kind {
        ActionKind::Move => Some(0),
        ActionKind::Look => Some(1),
        ActionKind::Interact | ActionKind::Write => Some(2),
        ActionKind::Vocalize => Some(3),
        ActionKind::Hold | ActionKind::Rest | ActionKind::Inspect => Some(4),
        ActionKind::Idle | ActionKind::Gesture => None,
    }
}

fn log_probability(logits: &[f32], mask: u32, chosen: u16, temperature: f32) -> ContractResult<f32> {
    bail_if!(chosen as usize >= logits.len() || mask & (1u32 << chosen) == 0, ERR_EVIDENCE);
    let active = || logits.iter().enumerate().filter(|(i, _)| mask & (1u32 << i) != 0).map(|(_, &v)| v as f64);
    let max = active().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = active().map(|v| ((v - max) / temperature as f64).exp()).sum();
    let res = ((logits[chosen as usize] as f64 - max) / temperature as f64 - sum.ln()) as f32;
    bail_if!(!res.is_finite(), ERR_EVIDENCE);
    Ok(res)
}

#[expect(
    clippy::too_many_arguments,
    reason = "training receipt binds dispatch and weight generations to captured logits, decoder inputs, and sampled motor selections"
)]
pub(crate) fn build_receipt(
    frame: &PerceptionFrame,
    dispatch_generation: u64,
    active_weight_generation: u64,
    enabled_channels: u32,
    sampling: GpuTrainingSamplingConfig,
    bits: &[u32],
    decoder_input_bits: &[u32],
    representative_index: u16,
    encoded_motor_indices: [u16; 6],
) -> ContractResult<GpuTrainingRolloutReceipt> {
    sampling.validate()?;
    bail_if!(
        bits.len() != frame.candidates().len()
            || bits.is_empty()
            || bits.len() > 32
            || enabled_channels == 0
            || !decoder_input_bits.len().is_multiple_of(bits.len())
            || !(24..=64).contains(&(decoder_input_bits.len() / bits.len())),
        ERR_EVIDENCE
    );
    let decoder_inputs: Vec<f32> = decoder_input_bits.iter().map(|&v| f32::from_bits(v)).collect();
    bail_if!(decoder_inputs.iter().any(|v| !v.is_finite()), ERR_EVIDENCE);
    let decoder_input_stride = decoder_inputs.len() / bits.len();
    let logits: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
    let (mut representative_mask, mut motor_masks, mut forced_motor_slots) =
        (0, [0; 6], Vec::with_capacity(bits.len()));
    for (i, c) in frame.candidates().iter().enumerate() {
        let m = slot(c.kind);
        forced_motor_slots.push(m.unwrap_or(4) as u8);
        if !logits[i].is_finite() {
            continue;
        }
        representative_mask |= 1u32 << i;
        if let Some(m) = m.filter(|&m| enabled_channels & (1u32 << m) != 0) {
            motor_masks[m] |= 1u32 << i;
        }
    }
    let mut factor_log_probabilities = [0.0; 7];
    factor_log_probabilities[0] =
        log_probability(&logits, representative_mask, representative_index, sampling.temperature)?;
    let forced = forced_motor_slots[representative_index as usize] as usize;
    let mut motor_indices = [u16::MAX; 6];
    let mut demonstrator = sampling.demonstrator;
    for motor in 0..6 {
        motor_indices[motor] = encoded_motor_indices[motor].checked_sub(1).unwrap_or(u16::MAX);
        if motor == forced {
            bail_if!(motor_indices[motor] != representative_index, ERR_EVIDENCE);
        } else if motor == 3 && motor_indices[motor] == u16::MAX && motor_masks[motor].count_ones() == 1 {
            let sole_vocal = motor_masks[motor].trailing_zeros() as u16;
            motor_masks[motor] = 0;
            if let Some(demo) = &mut demonstrator {
                if demo.motor_indices[motor] == sole_vocal {
                    demo.motor_indices[motor] = u16::MAX;
                }
            }
        } else if motor_masks[motor] == 0 {
            bail_if!(motor_indices[motor] != u16::MAX, ERR_EVIDENCE);
        } else {
            factor_log_probabilities[motor + 1] =
                log_probability(&logits, motor_masks[motor], motor_indices[motor], sampling.temperature)?;
        }
    }
    let policy_joint_log_probability = factor_log_probabilities.iter().sum();
    let (behavior, joint_log_probability) =
        behavior_probability(demonstrator, representative_index, motor_indices, policy_joint_log_probability)?;
    Ok(GpuTrainingRolloutReceipt {
        organism_id: frame.organism_id().raw(),
        tick: frame.tick().raw(),
        dispatch_generation,
        frame_digest: frame.frame_digest(),
        active_weight_generation,
        sampling,
        logits,
        decoder_inputs,
        decoder_input_stride,
        representative_mask,
        motor_masks,
        forced_motor_slots,
        representative_index,
        motor_indices,
        factor_log_probabilities,
        behavior,
        joint_log_probability,
        policy_joint_log_probability,
    })
}

const GAME_EXPLORATION_HOOK: &str = "fn game_exploration_enabled(header:GpuPerceptionHeader) -> bool {\n  // The feature-composed training shader replaces this single checked hook.\n  return true;\n}";

pub(crate) fn shader_source(source: &str) -> String {
    compose_training_source(source, include_str!("../shaders/training_rollout.wgsl"))
}

pub(crate) fn compose_training_source(source: &str, sampler: &str) -> String {
    let source = source.replace("\r\n", "\n");
    assert_eq!(
        source.matches("fn sparse_selector_request_spans_valid(header:GpuPerceptionHeader) -> bool {").count(),
        1,
        "training source must retain the checked common ABI hook"
    );
    let mut source = source.replace(
        "fn sparse_selector_request_spans_valid(header:GpuPerceptionHeader) -> bool {",
        "fn sparse_selector_request_spans_valid(header:GpuPerceptionHeader) -> bool {\n  if ((header.reserved & 0x80000000u) != 0u) {\n    let offset = header.reserved & 0x7fffffffu;\n    let count = arrayLength(&frame_payload_words);\n    if (offset >= count || count - offset < 11u || header.candidate_count > 32u) { return false; }\n    let temperature = bitcast<f32>(frame_payload_words[offset + 2u]);\n    return temperature >= 0.0001 && temperature <= 3.402823e38 && frame_payload_words[offset + 3u] <= 1u;\n  }",
    );
    if source.contains("fn select_candidate(") {
        assert_eq!(source.matches(GAME_EXPLORATION_HOOK).count(), 1);
        source = source.replace(GAME_EXPLORATION_HOOK, "fn game_exploration_enabled(header:GpuPerceptionHeader) -> bool {\n  return (header.reserved & 0x80000000u) == 0u;\n}");
        assert_eq!(source.matches("  let base = brain.selection_offset;").count(), 1);
        assert_eq!(source.matches("  let selection = load_speech_selection(brain.selection_offset);").count(), 1);
        source = source.replace(
            "if (header.reserved != 0u)",
            "if (header.reserved != 0u && (header.reserved & 0x80000000u) == 0u)",
        );
        source = source.replace("  let base = brain.selection_offset;", "  if ((header.reserved & 0x80000000u) != 0u) {\n    selected_candidate = training_sample(header, brain, 0u);\n    found = selected_candidate < header.candidate_count;\n    if (found) {\n      selected_logit = load_state_f32(brain.candidate_logit_offset + selected_candidate);\n      selected_confidence = load_candidate(header.candidate_offset + selected_candidate * 8u).confidence_q16;\n    }\n  }\n  let base = brain.selection_offset;");
        source = source.replace("  let selection = load_speech_selection(brain.selection_offset);", "  if ((header.reserved & 0x80000000u) != 0u) {\n    for (var slot=0u; slot<6u; slot++) {\n      motor_candidates[slot] = training_sample(header, brain, slot + 1u);\n      motor_found[slot] = motor_candidates[slot] < header.candidate_count;\n    }\n  }\n  let selection = load_speech_selection(brain.selection_offset);");
        source.push_str(&sampler.replace("\r\n", "\n"));
    }
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_policy_shader_and_probability_contract() {
        for source in [
            crate::CLOSED_LOOP_ENCODE_WGSL,
            crate::CLOSED_LOOP_RECURRENT_WGSL,
            crate::CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
            crate::CLOSED_LOOP_DECODE_WGSL,
            crate::CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
            crate::CLOSED_LOOP_ELIGIBILITY_WGSL,
            crate::CLOSED_LOOP_PLASTICITY_WGSL,
            crate::CLOSED_LOOP_CONSOLIDATE_WGSL,
            crate::CLOSED_LOOP_REPLAY_LEARNING_WGSL,
        ] {
            let source = shader_source(source);
            let module =
                naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap();
        }
        assert!(GpuTrainingSamplingConfig { seed: 1, counter: 0, temperature: f32::NAN, demonstrator: None }
            .validate()
            .is_err());
        let teacher = GpuTrainingDemonstratorAction {
            representative_index: 0,
            motor_indices: [u16::MAX, u16::MAX, u16::MAX, u16::MAX, 0, u16::MAX],
        };
        assert_eq!(
            behavior_probability(Some(teacher), 0, teacher.motor_indices, -2.0).unwrap(),
            (GpuTrainingBehaviorKind::Demonstrator, None)
        );
        assert_eq!(
            behavior_probability(None, 0, teacher.motor_indices, -2.0).unwrap(),
            (GpuTrainingBehaviorKind::OnPolicy, Some(-2.0))
        );
        assert!(behavior_probability(Some(teacher), 1, teacher.motor_indices, -2.0).is_err());
        let logits = [1000.0, 1000.0, f32::NAN];
        assert!((log_probability(&logits, 3, 0, 1.0).unwrap() + 2.0_f32.ln()).abs() < 1.0e-6);
        assert_eq!(log_probability(&logits, 1, 0, 0.5).unwrap(), 0.0);
        assert!(log_probability(&logits, 1, 1, 1.0).is_err() && log_probability(&logits, 1, u16::MAX, 1.0).is_err());
        assert_eq!((slot(ActionKind::Idle), slot(ActionKind::Gesture), slot(ActionKind::Rest)), (None, None, Some(4)));
    }

    #[test]
    fn training_receipt_handles_omitted_silent_ancillary_vocal_without_relaxing_primary_vocal() {
        use alife_core::{
            ActionCandidate, ActionId, ActionTarget, BodySnapshot, CandidateActionFamily, CandidateFeatureVector,
            CandidateObservationRef, Confidence, DurationTicks, HomeostaticSnapshot, NormalizedScalar, OrganismId,
            PerceptionContextBlock, PerceptionFrameDraft, Pose, SensorProfile, SensorProfileProvenance,
            SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, Vec3f, Velocity,
        };
        let (organism, tick) = (OrganismId(1), Tick::new(1));
        let mk = |i, id, kind, fam, effort| {
            ActionCandidate::new(
                i,
                id,
                kind,
                fam,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector::zero().with_intrinsic_action_basis(kind),
                Confidence::new(1.0).unwrap(),
                NormalizedScalar::new(effort).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap()
        };
        let candidates = vec![
            mk(0, ActionId(201), ActionKind::Move, CandidateActionFamily::Approach, 0.0),
            mk(1, ActionKind::Vocalize.canonical_id(), ActionKind::Vocalize, CandidateActionFamily::Other, 0.05),
        ];
        let frame = PerceptionFrameDraft::new(
            organism,
            tick,
            SensorProfile::GroundedObjectSlotsV1,
            SensorySnapshot::new(organism, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap(),
            BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
            HomeostaticSnapshot::baseline(tick),
            candidates,
            SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, tick)
                .unwrap(),
            Vec::new(),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
        let (enabled, logits, dec) = ((1 << 0) | (1 << 3), [1.5_f32.to_bits(), 0.25_f32.to_bits()], vec![0_u32; 48]);
        let sampling = GpuTrainingSamplingConfig { seed: 7, counter: 1, temperature: 1.0, demonstrator: None };
        let silent = build_receipt(&frame, 1, 1, enabled, sampling, &logits, &dec, 0, [1, 0, 0, 0, 0, 0]).unwrap();
        let active = build_receipt(&frame, 1, 1, enabled, sampling, &logits, &dec, 0, [1, 0, 0, 2, 0, 0]).unwrap();
        assert_eq!(
            (
                silent.motor_indices[3],
                silent.motor_masks[3],
                active.motor_indices[3],
                active.motor_masks[3],
                silent.policy_joint_log_probability.to_bits()
            ),
            (u16::MAX, 0, 1, 1 << 1, active.policy_joint_log_probability.to_bits())
        );
        let demo = GpuTrainingSamplingConfig {
            demonstrator: Some(GpuTrainingDemonstratorAction {
                representative_index: 0,
                motor_indices: [0, u16::MAX, u16::MAX, 1, u16::MAX, u16::MAX],
            }),
            ..sampling
        };
        let demo_silent = build_receipt(&frame, 1, 1, enabled, demo, &logits, &dec, 0, [1, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(
            (demo_silent.behavior, demo_silent.motor_indices[3]),
            (GpuTrainingBehaviorKind::Demonstrator, u16::MAX)
        );
        assert_eq!(
            build_receipt(&frame, 1, 1, enabled, sampling, &logits, &dec, 1, [1, 0, 0, 0, 0, 0]),
            Err(ERR_EVIDENCE)
        );
    }
}
