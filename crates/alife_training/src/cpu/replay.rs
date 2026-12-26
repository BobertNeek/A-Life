use super::{finite, invalid};
use crate::{TrainingError, TrainingGradientProbe, TrainingReplayEvaluation, TrainingSequence};
use alife_core::{ActivationFunction, BrainPhenotype, CompiledSynapseKind, DecoderHeadKind};

mod cadence_rows;
use cadence_rows::CadenceRows;

pub(super) fn route_fires(raw: u8, step: usize) -> bool {
    match raw {
        0 => true,
        1 | 2 => step.is_multiple_of(2),
        3 | 4 => step == 0,
        _ => false,
    }
}

fn cognitive_bound(p: &BrainPhenotype, legacy_memory_bound: f32) -> f32 {
    if p.candidate_decoder().memory_channel().map(|m| m.schema_version()) == Some(2) {
        0.5
    } else {
        legacy_memory_bound
    }
}

fn activate(x: f32, kind: ActivationFunction) -> f32 {
    match kind.raw() {
        0 => x,
        1 => x.max(0.),
        2 => x.tanh(),
        3 => 1. / (1. + (-x).exp()),
        _ => 0.,
    }
}

fn derivative(x: f32, kind: ActivationFunction) -> f32 {
    match kind.raw() {
        0 => 1.,
        1 => f32::from((x > 0.) as u8),
        2 => (1. - x * x).max(0.),
        3 => x * (1. - x),
        _ => 0.,
    }
}

/// Canonical edge order within each target/family, matching the WGSL summation.
pub(crate) struct SparseGraph {
    incoming: Vec<Vec<usize>>,
    decoders: [Vec<usize>; 8],
    speech_ids: Vec<usize>,
    cadence_rows: Option<CadenceRows>,
}

pub(crate) struct Tape {
    pub dendritic_work: u64,
    pub evaluation: TrainingReplayEvaluation,
    pub a: Vec<Vec<f32>>,
    pub m: Vec<Vec<f32>>,
    activated: Vec<Vec<f32>>,
    pub(crate) memory: Vec<Vec<f32>>,
    cognitive: Vec<Vec<f32>>,
}

impl SparseGraph {
    pub fn new(p: &BrainPhenotype) -> Self {
        let mut incoming = vec![Vec::new(); p.neuron_count() as usize];
        let mut decoders: [Vec<usize>; 8] = Default::default();
        let mut speech_ids = Vec::new();
        let expression = alife_core::phenotype::RecurrentExpression::for_brain(p);
        for (i, s) in p.synapses().iter().enumerate() {
            if expression.withdrawn(i) {
                continue;
            }
            match s.kind() {
                CompiledSynapseKind::Recurrent => incoming[s.target() as usize].push(i),
                CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::SpeechPayload => speech_ids.push(i),
                CompiledSynapseKind::Decoder(c) => decoders[c.family().raw() as usize].push(i),
            }
        }
        Self { incoming, decoders, speech_ids, cadence_rows: None }
    }

    pub(super) fn set_cadence_rows(&mut self, p: &BrainPhenotype, enabled: bool) {
        self.cadence_rows = enabled.then(|| {
            CadenceRows::new(&self.incoming, |id| {
                p.projections()[p.synapses()[id].route_index() as usize].update_cadence().raw()
            })
        });
    }

    pub(super) fn cadence_enabled(&self) -> bool {
        self.cadence_rows.is_some()
    }

    fn incoming_at(&self, target: usize, step: usize) -> &[usize] {
        self.cadence_rows.as_ref().map_or(&self.incoming[target], |c| c.row(target, step))
    }

    pub fn forward(&self, p: &BrainPhenotype, weights: &[f32], q: &TrainingSequence) -> Result<Tape, TrainingError> {
        self.forward_with_vnext(p, weights, q, &alife_core::VNextNeuralConfig::default(), &[], &mut Vec::new())
    }

    pub fn forward_with_vnext(
        &self,
        p: &BrainPhenotype,
        weights: &[f32],
        q: &TrainingSequence,
        vnext_cfg: &alife_core::VNextNeuralConfig,
        vnext_sparse_edges: &[(u32, u32, f32)],
        kv_scratchpad: &mut Vec<f32>,
    ) -> Result<Tape, TrainingError> {
        vnext_cfg.validate_for_neuron_count(p.neuron_count()).map_err(|_| invalid())?;
        if vnext_cfg.kv_scratchpad_enabled && kv_scratchpad.is_empty() {
            *kv_scratchpad = vec![0.0; alife_core::VNEXT_KV_LEN];
        }
        let split_bounds = p.candidate_decoder().memory_channel().is_some_and(|m| m.schema_version() == 2);
        let cognitive_limit = cognitive_bound(p, q.memory_candidate_gain);
        let n = p.neuron_count() as usize;
        // Each fixed vNext bank lives at a lobe-relative offset. Only
        // lobe starts double on the research layout. Gate IDs are already
        // packed for the target and must not be translated a second time.
        let scale = if n == alife_core::N4096ResearchLayoutV1::NEURON_COUNT as usize { 2 } else { 1 };
        let social_start = 384 * scale;
        let predictive = 896 * scale;
        let keys = 1600 * scale;
        let queries = keys + 32;
        let readout = keys + 64;
        let vocal = 1728 * scale + alife_core::SpeechDecoderLayoutV1::MOTOR_SOURCE_OFFSET as usize;
        let max_steps = (p.microstep_count() as usize).max(vnext_cfg.max_ponder_microsteps as usize);
        let (mut a, mut m, mut ema) = (
            vec![q.initial.activations.clone()],
            vec![q.initial.metabolic_load.clone()],
            q.initial.activity_ema.clone(),
        );
        let (mut activated, mut memory, mut cognitive) = (Vec::new(), Vec::new(), Vec::new());
        let mut dendritic_work = 0_u64;
        let mut evaluation = TrainingReplayEvaluation {
            candidate_logits: Vec::new(),
            final_activations: Vec::new(),
            final_activity_ema: Vec::new(),
            final_metabolic_load: Vec::new(),
        };
        let vnext_by_target: Option<Vec<Vec<(usize, f32)>>> = (!vnext_sparse_edges.is_empty()).then(|| {
            let mut b = vec![Vec::new(); n];
            for &(src, tgt, w) in vnext_sparse_edges {
                if (tgt as usize) < n && (src as usize) < n {
                    b[tgt as usize].push((src as usize, w));
                }
            }
            b
        });
        for tick in &q.ticks {
            let tick_steps = (tick.microstep_count as usize).min(max_steps);
            let struct_by_target: Option<Vec<Vec<&crate::TrainingFrozenSynapse>>> =
                (!tick.structural_synapses.is_empty()).then(|| {
                    let mut b = vec![Vec::new(); n];
                    for s in &tick.structural_synapses {
                        if (s.target as usize) < n {
                            b[s.target as usize].push(s);
                        }
                    }
                    b
                });
            for step in 0..max_steps {
                let (prev, prev_m) = (a.last().unwrap(), m.last().unwrap());
                if step >= tick_steps {
                    a.push(prev.clone());
                    m.push(prev_m.clone());
                    activated.push(vec![0.; n]);
                    continue;
                }
                let (mut next, mut next_m, mut act) = (vec![0.; n], vec![0.; n], vec![0.; n]);
                for target in 0..n {
                    let mut sum = 0.;
                    for &id in self.incoming_at(target, step) {
                        let s = &p.synapses()[id];
                        if tick.enabled_routes[s.route_index() as usize]
                            && route_fires(p.projections()[s.route_index() as usize].update_cadence().raw(), step)
                        {
                            sum += prev[s.source() as usize] * (weights[id] + tick.effective_weight_offsets[id]);
                        }
                    }
                    if let Some(buckets) = &struct_by_target {
                        for s in &buckets[target] {
                            if tick.enabled_routes[s.route as usize] && route_fires(s.cadence as u8, step) {
                                sum += prev[s.source as usize] * s.effective_weight;
                            }
                        }
                    }
                    if let Some(buckets) = &vnext_by_target {
                        for &(src, w) in &buckets[target] {
                            sum += prev[src] * w;
                        }
                    }
                    if vnext_cfg.silent_inner_speech
                        && step >= 1
                        && step + 1 < tick_steps
                        && (queries..queries + 16).contains(&target)
                        && n >= queries + 16
                    {
                        let lane = target - queries;
                        let social: f32 = (0..16).map(|k| prev[social_start + lane * 16 + k]).sum();
                        sum += vnext_cfg.inner_speech_gain * (social * 0.0625);
                    }
                    if vnext_cfg.lexical_mirror_enabled && step >= 1 && step + 1 < tick_steps && n >= vocal + 16 {
                        let mg = vnext_cfg.lexical_mirror_gain;
                        if (queries..queries + 16).contains(&target) {
                            sum -= mg * (prev[vocal + (target - queries)] - 0.55).max(0.0);
                        } else if (vocal + 8..vocal + 16).contains(&target) {
                            let vg = (0..8).fold(0.0_f32, |acc, k| acc.max((prev[vocal + k] - 0.55).max(0.0)));
                            if vg > 0.0 {
                                let lane = target - (vocal + 8);
                                sum += mg * vg * 0.5 * (prev[readout + lane * 2] + prev[readout + lane * 2 + 1]);
                            }
                        }
                    }
                    if vnext_cfg.kv_scratchpad_enabled
                        && kv_scratchpad.len() == alife_core::VNEXT_KV_LEN
                        && (readout..readout + 16).contains(&target)
                        && n >= readout + 16
                    {
                        let row = target - readout;
                        let dot: f32 = (0..16).map(|j| kv_scratchpad[row * 16 + j] * prev[queries + j]).sum();
                        sum += vnext_cfg.kv_read_gain * dot;
                    }
                    let mut dend = 0.;
                    for b in &q.initial.dendrites.branches()[q.initial.dendrites.target_span(target as u32)] {
                        let bs: f32 = b.inputs.iter().map(|i| prev[i.source as usize] * i.weight).sum();
                        let excess = (bs - b.threshold).max(0.);
                        if !vnext_cfg.gated_only_dendritic_atp || excess > 0. {
                            dendritic_work += 1 + b.inputs.len() as u64;
                        }
                        dend += excess.tanh() * b.output_gain;
                    }
                    let d = &p.neuron_dynamics()[target];
                    act[target] = activate(
                        d.bias() + tick.encoded_inputs[target] + tick.projection_gain * (sum + dend)
                            - d.homeostatic_gain() * prev_m[target]
                            - tick.local_threshold_shift,
                        d.activation(),
                    );
                    next[target] = (1. - d.leak()) * prev[target] + d.leak() * act[target];
                    next_m[target] = (d.metabolic_decay() * prev_m[target]
                        + (1. - d.metabolic_decay()) * next[target] * next[target])
                        .clamp(0., 1.);
                    ema[target] = (d.activity_ema_decay() * ema[target]
                        + (1. - d.activity_ema_decay()) * next[target].abs())
                    .clamp(0., 1.);
                }
                finite(&next)?;
                finite(&next_m)?;
                finite(&ema)?;
                a.push(next);
                m.push(next_m);
                activated.push(act);
            }
            let last = a.last().unwrap();
            if vnext_cfg.kv_scratchpad_enabled && kv_scratchpad.len() == alife_core::VNEXT_KV_LEN && n >= readout + 16 {
                if last[vnext_cfg.kv_reset_gate_neuron as usize] > 0.5 {
                    kv_scratchpad.fill(0.0);
                } else {
                    let wg = (last[vnext_cfg.kv_write_gate_neuron as usize] - 0.25).max(0.0) * vnext_cfg.kv_write_gain;
                    for ri in 0..16 {
                        let vi = last[keys + 16 + ri];
                        for cj in 0..16 {
                            let idx = ri * 16 + cj;
                            kv_scratchpad[idx] =
                                (kv_scratchpad[idx] * vnext_cfg.kv_decay + wg * vi * last[keys + cj]).clamp(-2.0, 2.0);
                        }
                    }
                }
            }
            let (mut logits, mut mem, mut cog) = (Vec::new(), Vec::new(), Vec::new());
            for c in &tick.candidates {
                let mut logit = p
                    .candidate_decoder()
                    .families()
                    .iter()
                    .find(|f| f.family() == c.family)
                    .ok_or_else(invalid)?
                    .bias()
                    + c.innate_bias;
                let (mut mv, mut cv) = (0., 0.);
                for &id in &self.decoders[c.family.raw() as usize] {
                    let s = &p.synapses()[id];
                    let CompiledSynapseKind::Decoder(coord) = s.kind() else { unreachable!() };
                    let v = c.decoder_inputs[coord.input_lane() as usize]
                        * (weights[id] + tick.effective_weight_offsets[id]);
                    match coord.head() {
                        DecoderHeadKind::ActionCandidate => logit += last[s.source() as usize] * v,
                        DecoderHeadKind::MemoryContext => mv += v,
                        DecoderHeadKind::CognitiveContext => cv += v,
                        _ => {}
                    }
                }
                if let Some(binding) = &c.memory_readout {
                    mv += binding.contribution();
                }
                if split_bounds && (!mv.is_finite() || !cv.is_finite()) {
                    return Err(invalid());
                }
                let (mt, ct) = (
                    mv.clamp(-q.memory_candidate_gain, q.memory_candidate_gain),
                    cv.clamp(-cognitive_limit, cognitive_limit),
                );
                if split_bounds {
                    logit += mt;
                    if !logit.is_finite() {
                        return Err(invalid());
                    }
                    logit += ct;
                } else {
                    logit += mt + ct;
                }
                logits.push(logit);
                mem.push(mv);
                cog.push(cv);
            }
            finite(&logits)?;
            if vnext_cfg.consequence_rollout_enabled
                && vnext_cfg.consequence_rollout_gain != 0.0
                && n >= predictive + 72
            {
                let mut top0 = None;
                let mut top1 = None;
                for (ci, &l) in logits.iter().enumerate() {
                    if top0.is_none_or(|(_, b0)| l > b0) {
                        top1 = top0;
                        top0 = Some((ci, l));
                    } else if top1.is_none_or(|(_, b1)| l > b1) {
                        top1 = Some((ci, l));
                    }
                }
                let threshold = vnext_cfg.ponder_conflict_margin;
                let conflict = threshold == 0.
                    || top0.zip(top1).is_some_and(|((_, first), (_, second))| first - second < threshold);
                if conflict {
                    for (cand, _) in [top0, top1].into_iter().flatten() {
                        let feats = &tick.candidates[cand].decoder_inputs;
                        let (mut db, mut dp, mut dv) = (0.0_f32, 0.0_f32, 0.0_f32);
                        for lane in 0..24.min(feats.len()) {
                            let f = feats[lane];
                            db += last[predictive + lane] * f;
                            dp += last[predictive + 24 + lane] * f;
                            dv += last[predictive + 48 + lane] * f;
                        }
                        logits[cand] += vnext_cfg.consequence_rollout_gain
                            * ((dv * 0.25).tanh() - (dp * 0.25).tanh() - (db * 0.25).tanh());
                    }
                    finite(&logits)?;
                }
            }
            evaluation.candidate_logits.push(logits);
            evaluation.final_activations.push(last.clone());
            evaluation.final_activity_ema.push(ema.clone());
            evaluation.final_metabolic_load.push(m.last().unwrap().clone());
            memory.push(mem);
            cognitive.push(cog);
        }
        Ok(Tape { evaluation, a, m, activated, memory, cognitive, dendritic_work })
    }

    pub fn backward(
        &self,
        p: &BrainPhenotype,
        weights: &[f32],
        q: &TrainingSequence,
        tape: &Tape,
        adjoints: &[Vec<f32>],
        speech_targets: &[Option<crate::ReplaySpeechTarget>],
    ) -> Result<TrainingGradientProbe, TrainingError> {
        if adjoints.len() != q.ticks.len() || speech_targets.len() != q.ticks.len() {
            return Err(invalid());
        }
        let (n, steps) = (p.neuron_count() as usize, p.microstep_count() as usize);
        let (mut ga, mut gm) = (vec![vec![0.; n]; tape.a.len()], vec![vec![0.; n]; tape.m.len()]);
        let (mut gradients, mut objective) = (vec![0.; weights.len()], 0_f64);
        self.speech_backward(p, weights, q, tape, speech_targets, &mut ga, &mut gradients, &mut objective)?;
        let cog_bound = cognitive_bound(p, q.memory_candidate_gain);
        for (t, (tick, adj)) in q.ticks.iter().zip(adjoints).enumerate() {
            if adj.len() != tick.candidates.len() {
                return Err(invalid());
            }
            finite(adj)?;
            if t < q.burn_in_ticks {
                if adj.iter().any(|&g| g != 0.) {
                    return Err(invalid());
                }
                continue;
            }
            let state = (t + 1) * steps;
            for (c, (cand, &g)) in tick.candidates.iter().zip(adj).enumerate() {
                objective += f64::from(g) * f64::from(tape.evaluation.candidate_logits[t][c]);
                for &id in &self.decoders[cand.family.raw() as usize] {
                    let s = &p.synapses()[id];
                    let CompiledSynapseKind::Decoder(coord) = s.kind() else { unreachable!() };
                    let inp = cand.decoder_inputs[coord.input_lane() as usize];
                    match coord.head() {
                        DecoderHeadKind::ActionCandidate => {
                            gradients[id] += g * tape.a[state][s.source() as usize] * inp;
                            ga[state][s.source() as usize] +=
                                g * inp * (weights[id] + tick.effective_weight_offsets[id]);
                        }
                        DecoderHeadKind::MemoryContext => {
                            let raw = tape.memory[t][c];
                            if raw > -q.memory_candidate_gain && raw < q.memory_candidate_gain {
                                gradients[id] += g * inp;
                            }
                        }
                        DecoderHeadKind::CognitiveContext => {
                            let raw = tape.cognitive[t][c];
                            if raw > -cog_bound && raw < cog_bound {
                                gradients[id] += g * inp;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for step in (q.burn_in_ticks * steps..q.ticks.len() * steps).rev() {
            let (tick, local) = (&q.ticks[step / steps], step % steps);
            if local >= tick.microstep_count as usize {
                for i in 0..n {
                    ga[step][i] += ga[step + 1][i];
                    gm[step][i] += gm[step + 1][i];
                }
                continue;
            }
            let mut delta = vec![0.; n];
            for i in 0..n {
                let d = &p.neuron_dynamics()[i];
                let out = tape.a[step + 1][i];
                let raw = d.metabolic_decay() * tape.m[step][i] + (1. - d.metabolic_decay()) * out * out;
                let gate = f32::from((raw > 0. && raw < 1.) as u8);
                let total = ga[step + 1][i] + gm[step + 1][i] * gate * 2. * (1. - d.metabolic_decay()) * out;
                delta[i] = total * d.leak() * derivative(tape.activated[step][i], d.activation());
                ga[step][i] += total * (1. - d.leak());
                gm[step][i] += gm[step + 1][i] * gate * d.metabolic_decay() - delta[i] * d.homeostatic_gain();
            }
            for (target, &dt) in delta.iter().enumerate() {
                for &id in self.incoming_at(target, local) {
                    let s = &p.synapses()[id];
                    if tick.enabled_routes[s.route_index() as usize]
                        && route_fires(p.projections()[s.route_index() as usize].update_cadence().raw(), local)
                    {
                        gradients[id] += dt * tape.a[step][s.source() as usize] * tick.projection_gain;
                        ga[step][s.source() as usize] +=
                            dt * (weights[id] + tick.effective_weight_offsets[id]) * tick.projection_gain;
                    }
                }
            }
            for s in &tick.structural_synapses {
                if tick.enabled_routes[s.route as usize] && route_fires(s.cadence as u8, local) {
                    ga[step][s.source as usize] += delta[s.target as usize] * s.effective_weight * tick.projection_gain;
                }
            }
            for b in q.initial.dendrites.branches() {
                let raw =
                    b.inputs.iter().map(|i| tape.a[step][i.source as usize] * i.weight).sum::<f32>() - b.threshold;
                if raw > 0. {
                    let v = raw.tanh();
                    let factor = delta[b.target as usize] * tick.projection_gain * b.output_gain * (1. - v * v);
                    for inp in &b.inputs {
                        ga[step][inp.source as usize] += factor * inp.weight;
                    }
                }
            }
        }
        finite(&gradients)?;
        if !objective.is_finite() {
            return Err(invalid());
        }
        Ok(TrainingGradientProbe { objective, gradients })
    }

    #[allow(clippy::too_many_arguments)]
    fn speech_backward(
        &self,
        p: &BrainPhenotype,
        weights: &[f32],
        q: &TrainingSequence,
        tape: &Tape,
        targets: &[Option<crate::ReplaySpeechTarget>],
        ga: &mut [Vec<f32>],
        gradients: &mut [f32],
        objective: &mut f64,
    ) -> Result<(), TrainingError> {
        let scales = crate::replay_speech_loss_scales(targets);
        let target_start = p.candidate_decoder().motor_start() as usize
            + alife_core::SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET as usize;
        let (source_start, steps, ids) = (target_start - 32, p.microstep_count() as usize, &self.speech_ids);
        for (tick, target) in targets.iter().enumerate() {
            let Some(target) = target else { continue };
            target.validate()?;
            if tick < q.burn_in_ticks {
                return Err(invalid());
            }
            let (state, ctx) = ((tick + 1) * steps, &q.ticks[tick]);
            let mut raw = [[0_f32; 32]; 6];
            for step in 0..6 {
                for &id in ids {
                    let s = &p.synapses()[id];
                    let (out, lane) = (s.target() as usize - target_start, s.source() as usize - source_start);
                    let inp = if step > 0 && lane >= 18 {
                        raw[step - 1][lane].tanh()
                    } else {
                        tape.a[state][s.source() as usize]
                    };
                    raw[step][out] += inp * (weights[id] + ctx.effective_weight_offsets[id]);
                }
            }
            let mut future = [0.; 32];
            for step in (0..6).rev() {
                let expected = target.step_logits(step);
                let mut deltas = [0.; 32];
                for out in 0..32 {
                    let w = if step < target.len() {
                        target.output_weight(out) * scales[usize::from(target.token.is_none())]
                    } else {
                        0.
                    };
                    let err = raw[step][out] - expected[out];
                    deltas[out] = 2. * w * err;
                    *objective += f64::from(w) * f64::from(err).powi(2);
                    if out >= 18 {
                        let a = raw[step][out].tanh();
                        deltas[out] += future[out] * (1. - a * a);
                    }
                }
                let mut in_grad = [0.; 32];
                for &id in ids {
                    let s = &p.synapses()[id];
                    let (out, lane) = (s.target() as usize - target_start, s.source() as usize - source_start);
                    let inp = if step > 0 && lane >= 18 {
                        raw[step - 1][lane].tanh()
                    } else {
                        tape.a[state][s.source() as usize]
                    };
                    gradients[id] += deltas[out] * inp;
                    in_grad[lane] += deltas[out] * (weights[id] + ctx.effective_weight_offsets[id]);
                }
                for lane in 0..32 {
                    if step == 0 || lane < 18 {
                        ga[state][source_start + lane] += in_grad[lane];
                    }
                }
                future = in_grad;
            }
        }
        Ok(())
    }
}
