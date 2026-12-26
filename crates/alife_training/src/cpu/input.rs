//! CPU spelling of the production encoder, conditional sampling and speech ABI.
use super::{finite, invalid, CpuFoundationTrainer};
use crate::{PpoJointAction, TrainingError, TrainingReplayCandidate, TrainingReplayTick};
use alife_core::*;

pub fn encode_cpu_frame(
    p: &BrainPhenotype,
    frame: &PerceptionFrame,
    recall: &FinalizedMemoryRecall,
    effects: &NeuralReceptorEffects,
    enabled_routes: Vec<bool>,
    structural_synapses: Vec<crate::TrainingFrozenSynapse>,
) -> Result<TrainingReplayTick, TrainingError> {
    recall.validate_for_frame(frame)?;
    effects.validate_contract()?;
    if effects.source_tick != frame.tick()
        || frame.sensor_profile() != p.sensor_profile()
        || (!frame.maze_heading2346()
            && frame.grounded_orientation_repertoire()
                != (p.sensor_profile() == SensorProfile::GroundedObjectSlotsV1
                    && p.cognitive_architecture().grounded_orientation_repertoire()))
        || enabled_routes.len() != p.projections().len()
    {
        return Err(invalid());
    }
    let sensory = frame.sensory().channels.as_flat_array();
    let b = frame.body().neural_projection(frame.sensor_profile());
    let (t, r, v, a) = (b.pose.translation, b.pose.rotation, b.velocity.linear, b.velocity.angular);
    let body = [t.x, t.y, t.z, r.x, r.y, r.z, r.w, v.x, v.y, v.z, a.x, a.y, a.z];
    let homeostasis = frame.homeostasis();
    let home: Vec<f32> = homeostasis.drives.to_array().into_iter().chain(homeostasis.hormones.to_array()).collect();
    let language = frame.sensory().language_prior_neural_lanes();
    let visible = (frame.sensor_profile() == SensorProfile::GroundedTerrainObjectPortsV2)
        .then(|| {
            alife_core::visible_object_neural::visible_object_neural_lanes(
                frame.sensor_profile(),
                frame.grounded_object_slots(),
            )
            .map_err(|_| invalid())
        })
        .transpose()?;
    let mut encoded = vec![0.; p.neuron_count() as usize];
    for asgn in p.sensor_encoder().assignments() {
        let idx = asgn.source_index() as usize;
        let src = match asgn.source_group() {
            SensorEncoderSourceGroup::SensoryChannel => sensory.get(idx).map(|x| x * effects.attention_gain),
            SensorEncoderSourceGroup::Body => body.get(idx).copied(),
            SensorEncoderSourceGroup::Homeostasis => home.get(idx).map(|x| x * effects.interoceptive_gain),
            SensorEncoderSourceGroup::HeardLanguage => language.get(idx).copied(),
            SensorEncoderSourceGroup::SemanticPrior => language.get(128 + idx).copied(),
            SensorEncoderSourceGroup::VisibleObject => {
                visible.as_ref().and_then(|v| v.get(idx)).map(|v| v * effects.attention_gain)
            }
        }
        .ok_or_else(invalid)?;
        let (min, max) = asgn.clamp_range();
        encoded[asgn.target_neuron() as usize] += (src * asgn.scale() + asgn.bias()).clamp(min, max);
    }
    let gate = (effects.structural_growth_gate + effects.sleep_gate + effects.consolidation_gate) / 3.;
    for val in &mut encoded {
        *val = (*val * effects.regional_excitability + (gate - 0.5) * 0.05).clamp(-1., 1.);
    }
    let proj = recall.cognitive_context().and_then(|c| c.cognitive_projection.as_ref()).ok_or_else(invalid)?;
    if proj.base_frame_digest != frame.base_digest() || proj.candidates.len() != frame.candidates().len() {
        return Err(invalid());
    }
    let candidates = frame
        .candidates()
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (m, cog) = (recall.context().candidates.get(i).ok_or_else(invalid)?, &proj.candidates[i]);
            if m.candidate_index as usize != i || cog.candidate_index as usize != i {
                return Err(invalid());
            }
            let mut inputs = [0.; 54];
            inputs[..24].copy_from_slice(&c.features.0);
            let (tc, fc) = (m.target_confidence.raw().clamp(0., 1.), m.family_confidence.raw().clamp(0., 1.));
            for (dst, src) in inputs[24..32].iter_mut().zip(m.target_latent) {
                *dst = src * tc;
            }
            for (dst, src) in inputs[32..36].iter_mut().zip(m.family_value) {
                *dst = src * fc;
            }
            inputs[36..54].copy_from_slice(&cog.decoder_values(true).map_err(|_| invalid())?);
            finite(&inputs)?;
            let fam = p.candidate_decoder().families().iter().find(|f| f.family() == c.family).ok_or_else(invalid)?;
            Ok(TrainingReplayCandidate {
                memory_readout: None,
                family: c.family,
                decoder_inputs: inputs,
                innate_bias: fam.innate_contribution(homeostasis.drives, c.features),
            })
        })
        .collect::<Result<Vec<_>, TrainingError>>()?;
    finite(&encoded)?;
    Ok(TrainingReplayTick {
        encoded_inputs: encoded,
        projection_gain: effects.projection_gain,
        local_threshold_shift: effects.local_threshold_shift,
        microstep_count: u32::from(p.microstep_count()),
        enabled_routes,
        effective_weight_offsets: vec![0.; p.synapses().len()],
        structural_synapses,
        candidates,
    })
}

pub fn apply_vnext_semantic_role_summary_cpu(
    encoded: &mut [f32],
    frame: &PerceptionFrame,
    effects: &NeuralReceptorEffects,
    vnext_cfg: &VNextNeuralConfig,
) {
    if !vnext_cfg.semantic_role_summary_enabled || encoded.len() < 2048 {
        return;
    }
    let language = frame.sensory().language_prior_neural_lanes();
    let mut heard = [0.0_f32; 128];
    heard.copy_from_slice(&language[..128]);
    let gate = (effects.structural_growth_gate + effects.sleep_gate + effects.consolidation_gate) / 3.0;
    write_semantic_summary(encoded, &heard, effects.regional_excitability, gate, vnext_cfg);
}

pub(crate) fn write_semantic_summary(
    encoded: &mut [f32],
    heard: &[f32; 128],
    excitability: f32,
    gate: f32,
    vnext_cfg: &VNextNeuralConfig,
) {
    let summary = alife_core::compute_semantic_role_summary_32(heard);
    let summary_start =
        if encoded.len() == alife_core::N4096ResearchLayoutV1::NEURON_COUNT as usize { 2 * 1952 + 64 } else { 2016 };
    for (lane, &s) in summary.iter().enumerate() {
        if s != 0.0 {
            encoded[summary_start + lane] =
                ((vnext_cfg.semantic_role_gain * s) * excitability + (gate - 0.5) * 0.05).clamp(-1.0, 1.0);
        }
    }
}

fn motor_slot(kind: ActionKind) -> Option<u8> {
    match kind {
        ActionKind::Move => Some(0),
        ActionKind::Look => Some(1),
        ActionKind::Interact | ActionKind::Write => Some(2),
        ActionKind::Vocalize => Some(3),
        ActionKind::Hold | ActionKind::Rest | ActionKind::Inspect => Some(4),
        _ => None,
    }
}

fn draw(seed: u32, counter: u32, factor: u32) -> f32 {
    let mut v = seed ^ counter.wrapping_mul(0x9e3779b9) ^ factor.wrapping_mul(0x85ebca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
    v ^= v >> 16;
    ((v >> 9) as f32 + 0.5) / 8388608.
}

fn sample(logits: &[f32], mask: u32, temp: f32, random: f32) -> Result<(u16, f32), TrainingError> {
    let max = logits
        .iter()
        .enumerate()
        .filter(|(i, _)| mask & (1 << i) != 0)
        .map(|(_, &x)| x)
        .fold(f32::NEG_INFINITY, f32::max);
    let (mut sum, mut vals) = (0., Vec::new());
    for (i, &l) in logits.iter().enumerate() {
        if mask & (1 << i) != 0 {
            let e = ((l - max) / temp).exp();
            sum += e;
            vals.push((i, e));
        }
    }
    if !sum.is_finite() || sum <= 0. {
        return Err(invalid());
    }
    let (mut cum, mut sel) = (0., vals.last().ok_or_else(invalid)?.0);
    for &(i, e) in &vals {
        cum += e;
        if random * sum < cum {
            sel = i;
            break;
        }
    }
    Ok((sel as u16, (logits[sel] - max) / temp - sum.ln()))
}

pub fn sample_cpu_joint_action(
    p: &BrainPhenotype,
    frame: &PerceptionFrame,
    logits: &[f32],
    seed: u32,
    counter: u32,
    temperature: f32,
) -> Result<PpoJointAction, TrainingError> {
    let count = logits.len();
    if count == 0 || count > 32 || frame.candidates().len() != count || !temperature.is_finite() || temperature <= 0. {
        return Err(invalid());
    }
    finite(logits)?;
    let channels = p.candidate_decoder().factorized_motor_channels(p)?;
    let enabled = |slot: usize| {
        channels.iter().any(|c| {
            matches!(
                (c, slot),
                (MotorChannel::Locomotion, 0)
                    | (MotorChannel::Orientation, 1)
                    | (MotorChannel::Manipulation, 2)
                    | (MotorChannel::Vocal, 3)
                    | (MotorChannel::Posture, 4)
                    | (MotorChannel::SpeciesSpecific(_), 5)
            )
        })
    };
    let rep_mask = u32::MAX >> (32 - count);
    let (mut motor_masks, mut forced_slots) = ([0; 6], Vec::with_capacity(count));
    for (i, c) in frame.candidates().iter().enumerate() {
        if let Some(s) = motor_slot(c.kind) {
            if enabled(s as usize) {
                motor_masks[s as usize] |= 1 << i;
            }
        }
        forced_slots.push(if matches!(c.kind, ActionKind::Idle | ActionKind::Gesture) {
            Some(4)
        } else {
            motor_slot(c.kind)
        });
    }
    let (rep, mut logp) = sample(logits, rep_mask, temperature, draw(seed, counter, 0))?;
    let forced = forced_slots[rep as usize];
    let mut motor_candidates = [None; 6];
    for slot in 0..6 {
        if forced == Some(slot as u8) {
            motor_candidates[slot] = Some(rep);
        } else if motor_masks[slot] != 0 {
            let (idx, lp) = sample(logits, motor_masks[slot], temperature, draw(seed, counter, slot as u32 + 1))?;
            motor_candidates[slot] = Some(idx);
            logp += lp;
        }
    }
    let action = PpoJointAction {
        candidate_count: count as u16,
        representative_mask: rep_mask,
        motor_masks,
        representative: rep,
        forced_slots,
        motor_candidates,
        old_joint_log_probability: logp,
        temperature,
    };
    action.validate(temperature)?;
    Ok(action)
}

/// Drops an ancillary Vocal selection when the speech head emitted no tokens,
/// matching `closed_loop_decode.wgsl` so natural silence neither constructs an
/// empty ancillary Vocal command nor credits ancillary Vocalize eligibility.
pub fn omit_silent_ancillary_vocal(
    action: &mut PpoJointAction,
    speech_payload: Option<&SpeechMotorPayload>,
) -> Result<(), TrainingError> {
    if speech_payload.is_none()
        && action.forced_slots.get(usize::from(action.representative)).copied().flatten() != Some(3)
        && action.motor_candidates[3].is_some()
        && action.motor_masks[3].count_ones() == 1
    {
        action.motor_candidates[3] = None;
        action.motor_masks[3] = 0;
    }
    action.validate(action.temperature)
}

pub fn decode_cpu_speech(
    founder: &CpuFoundationTrainer,
    activations: &[f32],
    offsets: &[f32],
) -> Result<Option<SpeechMotorPayload>, TrainingError> {
    decode_speech_weights(founder.phenotype(), founder.weights(), activations, offsets)
}

pub(crate) fn decode_speech_weights(
    p: &alife_core::BrainPhenotype,
    weights: &[f32],
    activations: &[f32],
    offsets: &[f32],
) -> Result<Option<SpeechMotorPayload>, TrainingError> {
    if activations.len() != p.neuron_count() as usize
        || offsets.len() != p.synapses().len()
        || weights.len() != p.synapses().len()
    {
        return Err(invalid());
    }
    let source =
        (p.candidate_decoder().motor_start() + alife_core::SpeechDecoderLayoutV1::MOTOR_SOURCE_OFFSET) as usize;
    let target =
        (p.candidate_decoder().motor_start() + alife_core::SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET) as usize;
    let ids: Vec<_> = p
        .synapses()
        .iter()
        .enumerate()
        .filter(
            |(_, s)| matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::SpeechPayload),
        )
        .collect();
    if p.speech_decoder().is_none() {
        return if ids.is_empty() { Ok(None) } else { Err(invalid()) };
    }
    if ids.len() != 1024 {
        return Err(invalid());
    }
    let mut inputs = [0.; 32];
    inputs.copy_from_slice(&activations[source..source + 32]);
    let (mut tokens, mut act, mut conf) = (Vec::new(), 0, 0.);
    for step in 0..6 {
        let mut outputs = [0_f32; 32];
        for &(i, s) in &ids {
            let out = (s.target() as usize).checked_sub(target).filter(|&x| x < 32).ok_or_else(invalid)?;
            let lane = (s.source() as usize).checked_sub(source).filter(|&x| x < 32).ok_or_else(invalid)?;
            outputs[out] += inputs[lane] * (weights[i] + offsets[i]);
        }
        finite(&outputs)?;
        for x in &mut outputs {
            *x = x.tanh();
        }
        if step == 0 {
            for i in 1..8 {
                if outputs[i] > outputs[act] {
                    act = i;
                }
            }
            conf = (outputs[act].abs().clamp(0., 1.) * 255.).round() / 255.;
        }
        if outputs[16] > 0. {
            let token = (0..8).fold(0u16, |t, b| if outputs[8 + b] > 0. { t | (1 << b) } else { t });
            if token != 0 {
                tokens.push(LanguageTokenId::new(token)?);
            }
        }
        if outputs[17] > 0. {
            break;
        }
        inputs[18..32].copy_from_slice(&outputs[18..32]);
    }
    if tokens.is_empty() {
        Ok(None)
    } else {
        Ok(Some(SpeechMotorPayload::try_new(SpeechActKind::try_from_raw(act as u8)?, tokens, Confidence::new(conf)?)?))
    }
}
