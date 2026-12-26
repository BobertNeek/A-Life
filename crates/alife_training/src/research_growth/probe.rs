//! Deterministic, device-free execution of both compiled graphs. These are
//! controlled neural stimuli, not an Island score or a promotion decision.
use alife_core::{CandidateActionFamily, LobeKind, PhenotypeGrowthReceipt};
use alife_gpu_backend::GpuV11CausalState;
use serde::{Deserialize, Serialize};

use super::{banks::Layout, ensure, Result, SealedBrain};
use crate::{
    cpu::{
        input::{decode_speech_weights, write_semantic_summary},
        replay::SparseGraph,
    },
    FoundationTrainerCheckpoint, TrainingFrozenSynapse, TrainingInitialState, TrainingReplayCandidate,
    TrainingReplayTick, TrainingSequence, VNextReplayContext,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeReport {
    pub ticks: usize,
    pub microsteps: usize,
    pub nonzero_inherited_activations: usize,
    pub candidate_logits: usize,
    pub unclamped_memory_readouts: usize,
    pub nonzero_memory_readouts: usize,
    pub speech_payloads_compared: usize,
    pub non_silent_payloads: usize,
    pub dendritic_work: u64,
    pub kv_words: usize,
    pub kv_updates: usize,
    pub max_anchor_error: f32,
    pub max_reserve_activation: f32,
}

pub(super) struct Probe {
    pub(super) activations: Vec<Vec<f32>>,
    metabolic: Vec<Vec<f32>>,
    ema: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
    pub(super) memory: Vec<Vec<f32>>,
    work: u64,
    kv: Vec<Vec<f32>>,
    speech: Vec<Option<alife_core::SpeechMotorPayload>>,
    microsteps: usize,
}

fn stimulus(index: usize) -> f32 {
    ((index.wrapping_mul(137) % 251) as f32 - 125.0) / 256.0
}

pub(super) fn evaluate(
    layout: &Layout,
    sealed: Option<&SealedBrain>,
    trainer: Option<&FoundationTrainerCheckpoint>,
) -> Result<Probe> {
    let p = layout.brain;
    let topology = &layout.topology.v11_checkpoint;
    let state = GpuV11CausalState::restore(topology.clone())?;
    let ctx = VNextReplayContext::from_causal_state(&state);
    let n = p.neuron_count() as usize;
    let mut initial = TrainingInitialState {
        activations: vec![0.0; n],
        activity_ema: vec![0.0; n],
        metabolic_load: vec![0.0; n],
        dendrites: topology.dendritic_branches.clone(),
    };
    let mut offsets = vec![0.; p.synapses().len()];
    let mut structural = Vec::new();
    let offset = |i: usize| {
        let Some(snapshot) = sealed else {
            return 0.0;
        };
        let b = &snapshot.parts;
        let (lifetime, fast) = if b.active_weight_bank == 0 {
            (&b.lifetime_bank_0_bits, &b.fast_bank_0_bits)
        } else {
            (&b.lifetime_bank_1_bits, &b.fast_bank_1_bits)
        };
        f32::from_bits(lifetime[i]) + f32::from_bits(layout.topology.alpha_bits[i]) * f32::from_bits(fast[i])
    };
    if let Some(snapshot) = sealed {
        let b = &snapshot.parts;
        let active = if b.active_activation_side == 0 { &b.activation_a_bits } else { &b.activation_b_bits };
        for (i, &bits) in active.iter().enumerate() {
            initial.activations[i] = f32::from_bits(bits);
            initial.activity_ema[i] = f32::from_bits(b.neuron_homeostasis_bits[2 * i]);
            initial.metabolic_load[i] = f32::from_bits(b.neuron_homeostasis_bits[2 * i + 1]);
        }
        for (out, &id) in offsets.iter_mut().zip(&layout.local) {
            *out = offset(id);
        }
    }
    for (edge, &local) in topology.sparse_spans.iter().flat_map(|span| &span.edges).zip(&layout.structural) {
        let projection = p.projections().get(edge.route as usize).ok_or("unsupported structural route")?;
        structural.push(TrainingFrozenSynapse {
            source: edge.source,
            target: edge.target,
            route: edge.route,
            cadence: projection.update_cadence().raw().into(),
            effective_weight: edge.weight + offset(local),
        });
    }
    let weights = trainer
        .map_or_else(|| p.synapses().iter().map(|s| s.genetic_weight()).collect::<Vec<_>>(), |cp| cp.weights.clone());
    let executive =
        p.lobe_layout().region(LobeKind::WorkingContextExecutive).ok_or("missing executive lobe")?.start as usize;
    let vocal =
        p.candidate_decoder().motor_start() as usize + alife_core::SpeechDecoderLayoutV1::MOTOR_SOURCE_OFFSET as usize;
    let maximum = u32::from(ctx.effective_microsteps(p));
    let graph = SparseGraph::new(p);
    let mut kv = ctx.initial_kv_scratchpad.clone();
    let mut result = Probe {
        activations: Vec::new(),
        metabolic: Vec::new(),
        ema: Vec::new(),
        logits: Vec::new(),
        memory: Vec::new(),
        work: 0,
        kv: vec![kv.clone()],
        speech: Vec::new(),
        microsteps: 0,
    };
    for (step, count) in [maximum, 2, maximum, 1, maximum, 3].into_iter().enumerate() {
        let mut encoded = vec![0.; n];
        for a in p.sensor_encoder().assignments() {
            let (lo, hi) = a.clamp_range();
            let signal = stimulus(step * 43 + usize::from(a.source_index()) + a.source_group().raw() as usize * 83);
            encoded[a.target_neuron() as usize] += (signal * a.scale() + a.bias()).clamp(lo, hi);
        }
        if ctx.config.semantic_role_summary_enabled {
            let heard = std::array::from_fn(|i| stimulus(i + 97 * step));
            write_semantic_summary(&mut encoded, &heard, 1.0, 0.5, &ctx.config);
        }
        // Probe write, read, reset and recurrence independently of the
        // configured gate IDs. A misplaced gate cannot move its own stimulus.
        for lane in 0..48 {
            encoded[executive + lane] += stimulus(lane + 73 * step);
        }
        encoded[executive + 48] = if step == 0 || step == 4 { 3.0 } else { -2.0 };
        encoded[executive + 49] = if step == 2 { 3.0 } else { -2.0 };
        encoded[vocal + step] += 2.0;
        let candidates = (0..8)
            .map(|f| {
                Ok(TrainingReplayCandidate {
                    family: CandidateActionFamily::try_from_raw(f)?,
                    decoder_inputs: std::array::from_fn(|i| stimulus(i + f as usize * 37 + 67 * step)),
                    innate_bias: stimulus(f as usize + 99 * step),
                    memory_readout: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tick = TrainingReplayTick {
            encoded_inputs: encoded,
            projection_gain: 0.7 + step as f32 / 16.0,
            local_threshold_shift: stimulus(1 + step) / 4.0,
            microstep_count: count,
            enabled_routes: (0..p.projections().len()).map(|r| step != 1 || r % 3 != 0).collect(),
            effective_weight_offsets: offsets.clone(),
            structural_synapses: structural.clone(),
            candidates,
        };
        let sequence = TrainingSequence {
            phenotype_hash: p.phenotype_hash(),
            initial,
            ticks: vec![tick],
            burn_in_ticks: 0,
            memory_candidate_gain: p
                .candidate_decoder()
                .memory_channel()
                .ok_or("missing memory plan")?
                .max_candidate_gain(),
        };
        sequence.validate_for_vnext(p, Some(&ctx))?;
        let tape = graph.forward_with_vnext(p, &weights, &sequence, &ctx.config, &ctx.sparse_edges, &mut kv)?;
        initial = sequence.initial;
        initial.activations = tape.evaluation.final_activations[0].clone();
        initial.metabolic_load = tape.evaluation.final_metabolic_load[0].clone();
        initial.activity_ema = tape.evaluation.final_activity_ema[0].clone();
        result.speech.push(decode_speech_weights(p, &weights, &initial.activations, &offsets)?);
        result.microsteps += count as usize;
        result.work += tape.dendritic_work;
        result.kv.push(kv.clone());
        // The training tape includes the opening row and pads throttled
        // ticks for BPTT. Count only executed microsteps in the evidence.
        result.activations.extend(tape.a.into_iter().skip(1).take(count as usize));
        result.metabolic.extend(tape.m.into_iter().skip(1).take(count as usize));
        result.ema.extend(tape.evaluation.final_activity_ema);
        result.logits.extend(tape.evaluation.candidate_logits);
        // Two different raw readouts can saturate at the same family bound.
        result.memory.extend(tape.memory);
    }
    Ok(result)
}

pub(super) fn compare(a: &Probe, b: &Probe, receipt: &PhenotypeGrowthReceipt) -> Result<ProbeReport> {
    ensure(
        a.microsteps == b.microsteps
            && a.activations.len() == a.microsteps
            && a.metabolic.len() == a.microsteps
            && a.work == b.work
            && a.logits == b.logits
            && a.memory == b.memory
            && a.memory.iter().flatten().all(|v| v.is_finite())
            && a.kv == b.kv
            && a.kv.iter().flatten().all(|v| v.is_finite())
            && a.speech == b.speech,
        "candidate logits, raw memory, dendritic cost, KV transitions or speech differ",
    )?;
    let anchors = &receipt.source_to_target_neurons;
    ensure(*anchors == alife_core::N4096ResearchLayoutV1::neuron_anchors(), "invalid probe coordinates")?;
    let mut inherited = vec![false; 4096];
    for &id in anchors {
        inherited[id as usize] = true;
    }
    let mut max_anchor_error = 0.0_f32;
    let mut max_reserve_activation = 0.0_f32;
    for (before, after) in [(&a.activations, &b.activations), (&a.metabolic, &b.metabolic), (&a.ema, &b.ema)] {
        ensure(before.len() == after.len(), "different microstep counts")?;
        for (x, y) in before.iter().zip(after) {
            ensure(x.len() == anchors.len() && y.len() == inherited.len(), "invalid probe shape")?;
            for (&value, &id) in x.iter().zip(anchors) {
                ensure(value.is_finite() && y[id as usize].is_finite(), "nonfinite anchor state")?;
                max_anchor_error = max_anchor_error.max((value - y[id as usize]).abs());
            }
            for (&value, &is_anchor) in y.iter().zip(&inherited) {
                if is_anchor {
                    continue;
                }
                ensure(value.is_finite(), "nonfinite reserve state")?;
                max_reserve_activation = max_reserve_activation.max(value.abs());
            }
        }
    }
    ensure(max_anchor_error == 0. && max_reserve_activation == 0., "changed activation or non-dormant reserve")?;
    Ok(ProbeReport {
        ticks: a.logits.len(),
        microsteps: a.microsteps,
        nonzero_inherited_activations: a.activations.iter().flatten().filter(|&&v| v != 0.).count(),
        candidate_logits: a.logits.iter().map(Vec::len).sum(),
        unclamped_memory_readouts: a.memory.iter().map(Vec::len).sum(),
        nonzero_memory_readouts: a.memory.iter().flatten().filter(|&&v| v != 0.).count(),
        speech_payloads_compared: a.speech.len(),
        non_silent_payloads: a.speech.iter().flatten().count(),
        dendritic_work: a.work,
        kv_words: a.kv[0].len(),
        kv_updates: a.kv.windows(2).filter(|w| w[0] != w[1]).count(),
        max_anchor_error,
        max_reserve_activation,
    })
}
