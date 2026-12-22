//! Per-organism sparse recurrent and waking plasticity state.
use super::{finite, invalid, CpuFoundationTrainer};
use crate::{PpoJointAction, TrainingError, TrainingInitialState, TrainingReplayTick, TrainingSequence};
use alife_core::{
    ActionId, BrainPhenotype, CandidateFeatureDigest, CompiledSynapseKind, DecoderHeadKind, DevelopmentState,
    ExperiencePatch, ExperienceSequenceId, JointActionSelectionV1, NeuralReceptorEffects, NeuralReceptorFrame,
    OrganismId, OutcomeCreditPacket, PerceptionFrameDigest, PhenotypeHash, PlasticityGenomeParameters, Validate,
};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CpuOrganismCheckpoint {
    pub schema_version: u32,
    pub organism_id: OrganismId,
    pub phenotype_hash: PhenotypeHash,
    pub neural: TrainingInitialState,
    pub inactive_activations: Vec<f32>,
    pub lifetime: Vec<f32>,
    pub fast: Vec<f32>,
    pub eligibility: Vec<f32>,
    pub last_decision_tick: Option<u64>,
    pub last_outcome_tick: Option<u64>,
    pub weight_generation: u64,
    pub dispatch_generation: u64,
    pub active_activation_side: u8,
}

#[derive(Debug, Clone)]
pub struct CpuDecisionBinding {
    pub sequence_id: ExperienceSequenceId,
    pub frame_digest: PerceptionFrameDigest,
    pub action_id: ActionId,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub dispatch_generation: u64,
    pub active_activation_side: u8,
    pub joint_selection: JointActionSelectionV1,
}

#[derive(Clone)]
struct Pending {
    tick: u64,
    context: TrainingReplayTick,
    pre: Vec<f32>,
    staged: Option<Vec<f32>>,
    representative: Option<u16>,
    binding: Option<CpuDecisionBinding>,
}

#[derive(Clone)]
pub struct CpuOrganismState {
    expression: alife_core::phenotype::RecurrentExpression,
    checkpoint: CpuOrganismCheckpoint,
    pending: Option<Pending>,
}

pub struct CpuDecisionOutput {
    pub dendritic_work: u64,
    pub candidate_logits: Vec<f32>,
    pub initial: TrainingInitialState,
    pub replay_tick: TrainingReplayTick,
    pub dispatch_generation: u64,
    pub active_activation_side: u8,
}

impl CpuOrganismState {
    pub fn new(p: &BrainPhenotype, id: OrganismId, initial: TrainingInitialState) -> Result<Self, TrainingError> {
        let count = p.synapses().len();
        Self::from_checkpoint(
            p,
            CpuOrganismCheckpoint {
                schema_version: 2,
                organism_id: id,
                phenotype_hash: p.phenotype_hash(),
                inactive_activations: vec![0.; p.neuron_count() as usize],
                neural: initial,
                lifetime: vec![0.; count],
                fast: vec![0.; count],
                eligibility: vec![0.; count],
                last_decision_tick: None,
                last_outcome_tick: None,
                weight_generation: 0,
                dispatch_generation: 0,
                active_activation_side: 0,
            },
        )
    }

    pub fn from_checkpoint(p: &BrainPhenotype, cp: CpuOrganismCheckpoint) -> Result<Self, TrainingError> {
        cp.organism_id.validate()?;
        let (n, count) = (p.neuron_count() as usize, p.synapses().len());
        if cp.schema_version != 2
            || cp.phenotype_hash != p.phenotype_hash()
            || cp.active_activation_side > 1
            || cp.neural.activations.len() != n
            || cp.inactive_activations.len() != n
            || cp.neural.activity_ema.len() != n
            || cp.neural.metabolic_load.len() != n
            || cp.lifetime.len() != count
            || cp.fast.len() != count
            || cp.eligibility.len() != count
            || cp.neural.activity_ema.iter().chain(&cp.neural.metabolic_load).any(|v| !(0.0..=1.0).contains(v))
            || cp.last_outcome_tick.is_some() != cp.last_decision_tick.is_some()
            || (cp.last_decision_tick.is_none() && cp.eligibility.iter().any(|&e| e != 0.))
            || cp.last_outcome_tick.zip(cp.last_decision_tick).is_some_and(|(o, d)| o < d)
        {
            return Err(invalid());
        }
        for xs in [
            &cp.neural.activations,
            &cp.inactive_activations,
            &cp.neural.activity_ema,
            &cp.neural.metabolic_load,
            &cp.lifetime,
            &cp.fast,
            &cp.eligibility,
        ] {
            finite(xs)?;
        }
        cp.neural.dendrites.validate_for_neuron_count(p.neuron_count())?;
        Ok(Self { expression: alife_core::phenotype::RecurrentExpression::for_brain(p), checkpoint: cp, pending: None })
    }

    pub fn checkpoint(&self) -> Result<CpuOrganismCheckpoint, TrainingError> {
        if self.pending.is_some() {
            return Err(invalid());
        }
        Ok(self.checkpoint.clone())
    }

    pub fn neural_state(&self) -> &TrainingInitialState {
        &self.checkpoint.neural
    }

    pub fn effective_offsets(&self, p: &BrainPhenotype) -> Result<Vec<f32>, TrainingError> {
        if self.checkpoint.phenotype_hash != p.phenotype_hash() {
            return Err(invalid());
        }
        let offsets: Vec<f32> = p
            .synapses()
            .iter()
            .enumerate()
            .map(|(i, s)| self.checkpoint.lifetime[i] + s.alpha() * self.checkpoint.fast[i])
            .collect();
        finite(&offsets)?;
        Ok(offsets)
    }

    pub fn advance(
        &mut self,
        founder: &CpuFoundationTrainer,
        context: TrainingReplayTick,
        effects: &NeuralReceptorEffects,
    ) -> Result<CpuDecisionOutput, TrainingError> {
        self.advance_with_vnext(founder, context, effects, None)
    }

    pub fn advance_with_vnext(
        &mut self,
        founder: &CpuFoundationTrainer,
        mut context: TrainingReplayTick,
        effects: &NeuralReceptorEffects,
        vnext: Option<&mut crate::VNextReplayContext>,
    ) -> Result<CpuDecisionOutput, TrainingError> {
        effects.validate_contract()?;
        let (tick, p) = (effects.source_tick.raw(), founder.phenotype());
        if self.pending.is_some()
            || !founder.live_readout_policy_is_valid()
            || self.checkpoint.last_outcome_tick.is_some_and(|t| tick < t)
            || self.checkpoint.last_decision_tick.is_some_and(|t| tick <= t)
        {
            return Err(invalid());
        }
        context.projection_gain = effects.projection_gain;
        context.local_threshold_shift = effects.local_threshold_shift;
        context.effective_weight_offsets = self.effective_offsets(p)?;
        let initial = self.checkpoint.neural.clone();
        let q = TrainingSequence {
            phenotype_hash: p.phenotype_hash(),
            initial: initial.clone(),
            ticks: vec![context.clone()],
            burn_in_ticks: 0,
            memory_candidate_gain: p.candidate_decoder().memory_channel().map_or(0., |m| m.max_candidate_gain()),
        };
        let generation = self.checkpoint.dispatch_generation.checked_add(1).ok_or_else(invalid)?;
        let tape = match vnext {
            Some(v) => founder.forward_with_vnext(&q, v)?,
            None => founder.forward(&q)?,
        };
        let pre = if context.microstep_count == 0 {
            self.checkpoint.inactive_activations.clone()
        } else {
            tape.a[context.microstep_count as usize - 1].clone()
        };
        let logits = tape.evaluation.candidate_logits[0].clone();
        self.checkpoint.inactive_activations = pre.clone();
        self.checkpoint.neural = TrainingInitialState {
            activations: tape.evaluation.final_activations[0].clone(),
            activity_ema: tape.evaluation.final_activity_ema[0].clone(),
            metabolic_load: tape.evaluation.final_metabolic_load[0].clone(),
            dendrites: initial.dendrites.clone(),
        };
        self.checkpoint.dispatch_generation = generation;
        self.checkpoint.active_activation_side ^= (context.microstep_count & 1) as u8;
        self.pending =
            Some(Pending { tick, context: context.clone(), pre, staged: None, representative: None, binding: None });
        Ok(CpuDecisionOutput {
            dendritic_work: tape.dendritic_work,
            candidate_logits: logits,
            initial,
            replay_tick: context,
            dispatch_generation: generation,
            active_activation_side: self.checkpoint.active_activation_side,
        })
    }

    pub fn stage_selection(
        &mut self,
        p: &BrainPhenotype,
        action: &PpoJointAction,
        binding: CpuDecisionBinding,
        speech_receipt: bool,
    ) -> Result<(), TrainingError> {
        action.validate(action.temperature)?;
        binding.joint_selection.validate()?;
        let pending = self.pending.as_ref().ok_or_else(invalid)?;
        if pending.staged.is_some()
            || action.candidate_count as usize != pending.context.candidates.len()
            || self.checkpoint.phenotype_hash != p.phenotype_hash()
            || binding.dispatch_generation != self.checkpoint.dispatch_generation
            || binding.active_activation_side != self.checkpoint.active_activation_side
            || binding.joint_selection.candidate_slots() != action.motor_candidates.map(|i| i.map_or(0, |i| i + 1))
        {
            return Err(invalid());
        }
        let elapsed = self.checkpoint.last_decision_tick.map_or(0, |old| pending.tick - old);
        let mut selected = vec![action.representative as usize];
        for idx in action.motor_candidates.into_iter().flatten() {
            if !selected.contains(&(idx as usize)) {
                selected.push(idx as usize);
            }
        }
        let vocal = action.motor_candidates[3].is_some();
        let mut staged = self.checkpoint.eligibility.clone();
        let acts = &self.checkpoint.neural.activations;
        for (i, s) in p.synapses().iter().enumerate() {
            let rec = &p.plasticity_receptors()[s.receptor_index() as usize];
            let local = match s.kind() {
                CompiledSynapseKind::Recurrent
                    if !self.expression.withdrawn(i) && pending.context.enabled_routes[s.route_index() as usize] =>
                {
                    pending.pre[s.source() as usize] * acts[s.target() as usize]
                }
                CompiledSynapseKind::Recurrent => 0.,
                CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::SpeechPayload => {
                    if speech_receipt && vocal {
                        acts[s.source() as usize] * acts[s.target() as usize]
                    } else {
                        0.
                    }
                }
                CompiledSynapseKind::Decoder(c) => selected
                    .iter()
                    .filter_map(|&j| {
                        let cand = &pending.context.candidates[j];
                        (cand.family == c.family()).then(|| {
                            cand.decoder_inputs[c.input_lane() as usize]
                                * if c.head() == DecoderHeadKind::ActionCandidate {
                                    acts[s.source() as usize]
                                } else {
                                    1.
                                }
                        })
                    })
                    .sum(),
            };
            let next = decay(rec.eligibility_decay(), elapsed) * staged[i] + local;
            finite(&[next])?;
            staged[i] = if matches!(s.kind(), CompiledSynapseKind::Recurrent)
                && !pending.context.enabled_routes[s.route_index() as usize]
            {
                next
            } else {
                next.clamp(-1., 1.)
            };
        }
        let pending = self.pending.as_mut().unwrap();
        pending.staged = Some(staged);
        pending.representative = Some(action.representative);
        pending.binding = Some(binding);
        Ok(())
    }

    pub fn apply_credit(
        &mut self,
        founder: &CpuFoundationTrainer,
        patch: &ExperiencePatch,
        receptors: &NeuralReceptorFrame,
        development: &DevelopmentState,
        parameters: &PlasticityGenomeParameters,
    ) -> Result<(), TrainingError> {
        let p = founder.phenotype();
        if p.phenotype_hash() != self.checkpoint.phenotype_hash || !founder.live_readout_policy_is_valid() {
            return Err(invalid());
        }
        let credit = OutcomeCreditPacket::from_sealed_patch(patch)?;
        if credit.policy_backend() != alife_core::PolicyBackend::NeuralClosedLoopCpu {
            return Err(invalid());
        }
        let pending = self.pending.as_ref().ok_or_else(invalid)?;
        let staged = pending.staged.as_ref().ok_or_else(invalid)?;
        let binding = pending.binding.as_ref().ok_or_else(invalid)?;
        binding.joint_selection.validate_decision(patch.decision())?;
        if credit.organism_id() != self.checkpoint.organism_id
            || credit.phenotype_hash() != self.checkpoint.phenotype_hash
            || credit.originating_tick().raw() != pending.tick
            || credit.outcome_tick().raw() < pending.tick
            || Some(credit.selected_candidate()) != pending.representative
            || credit.sequence_id() != binding.sequence_id
            || credit.frame_digest() != binding.frame_digest
            || credit.selected_action() != binding.action_id
            || credit.candidate_feature_digest() != binding.candidate_feature_digest
            || credit.dispatch_generation() != binding.dispatch_generation
            || credit.active_activation_side() != binding.active_activation_side
            || pending.context.candidates[credit.selected_candidate() as usize].family != credit.selected_family()
        {
            return Err(invalid());
        }
        let credit = credit.with_biochemical_receptors(receptors)?;
        let mut dev = alife_gpu_backend::GpuDevelopmentalPlasticity::default();
        dev.update(p, development, parameters)?;
        let frame = credit.modulator().frame();
        let mut next = self.checkpoint.clone();
        next.weight_generation = next.weight_generation.checked_add(1).ok_or_else(invalid)?;
        let dt = credit.outcome_tick().raw() - pending.tick;
        for (i, s) in p.synapses().iter().enumerate() {
            let r = &p.plasticity_receptors()[s.receptor_index() as usize];
            let factor = r.receptor_profile().project(&frame)?;
            let recurrent = matches!(s.kind(), CompiledSynapseKind::Recurrent);
            let rate = |base: f32, lane: usize| dev.effective_rate(base, recurrent.then(|| s.route_index()), lane);
            let (min, max) = r.fast_weight_bounds();
            next.fast[i] = waking_fast_update(
                founder.weights()[i],
                next.lifetime[i],
                next.fast[i],
                s.alpha(),
                next.neural.activations[s.target() as usize],
                staged[i] * decay(r.eligibility_decay(), dt),
                rate(r.learning_rate(), 1),
                rate(r.normalization_rate(), 3),
                factor,
                min,
                max,
            )?;
        }
        next.eligibility = staged.clone();
        next.last_decision_tick = Some(pending.tick);
        next.last_outcome_tick = Some(credit.outcome_tick().raw());
        self.checkpoint = next;
        self.pending = None;
        Ok(())
    }

    pub fn consolidate_sleep(
        &mut self,
        founder: &CpuFoundationTrainer,
        evidence: &alife_core::sleep::SleepReplayEvidence,
        development: &DevelopmentState,
        parameters: &PlasticityGenomeParameters,
    ) -> Result<(), TrainingError> {
        let p = founder.phenotype();
        if self.pending.is_some() || self.checkpoint.phenotype_hash != p.phenotype_hash() {
            return Err(invalid());
        }
        evidence.validate_contract()?;
        evidence.batch.validate_contract(
            p.replay_capture_plan().event_capacity(),
            p.replay_capture_plan().sample_capacity(),
            p.synapses().len() as u32,
        )?;
        if evidence.prediction_targets.iter().any(|t| t.organism_id != self.checkpoint.organism_id)
            || evidence.batch.synapse_spans.iter().map(|s| s.local_synapse_id).ne(p
                .replay_capture_plan()
                .global_synapse_ids()
                .iter()
                .copied())
        {
            return Err(invalid());
        }
        let mut dev = alife_gpu_backend::GpuDevelopmentalPlasticity::default();
        dev.update(p, development, parameters)?;
        let mut next = self.checkpoint.clone();
        for span in &evidence.batch.synapse_spans {
            let i = span.local_synapse_id as usize;
            let s = &p.synapses()[i];
            let r = &p.plasticity_receptors()[s.receptor_index() as usize];
            let mut credit = 0.;
            for sample in &evidence.batch.eligibility_samples
                [span.sample_start as usize..(span.sample_start + span.sample_count) as usize]
            {
                credit += f32::from(sample.eligibility_q15) / 32767.
                    * r.receptor_profile()
                        .project(&evidence.batch.events[sample.event_index as usize].modulator.frame())?;
            }
            let route = matches!(s.kind(), CompiledSynapseKind::Recurrent).then(|| s.route_index());
            let rate = dev.effective_rate(r.sleep_replay_rate(), route, 2);
            let (min, max) = r.fast_weight_bounds();
            if rate != 0.0 {
                next.fast[i] = (next.fast[i] + rate * s.alpha() * credit).clamp(min, max);
            }
        }
        let plan = p.sleep_consolidation_plan();
        for (i, s) in p.synapses().iter().enumerate() {
            if p.plasticity_receptors()[s.receptor_index() as usize].is_delta_enabled() {
                next.lifetime[i] = (next.lifetime[i] + p.effective_sleep_staging_rate() * next.fast[i])
                    .clamp(-plan.weight_limit(), plan.weight_limit());
                next.fast[i] *= 1. - plan.fast_decay_rate();
            }
        }
        next.eligibility.fill(0.);
        next.weight_generation = next.weight_generation.checked_add(1).ok_or_else(invalid)?;
        finite(&next.fast)?;
        finite(&next.lifetime)?;
        self.checkpoint = next;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn waking_fast_update(
    genetic: f32,
    lifetime: f32,
    fast: f32,
    alpha: f32,
    post: f32,
    eligibility: f32,
    learning_rate: f32,
    normalization_rate: f32,
    factor: f32,
    min: f32,
    max: f32,
) -> Result<f32, TrainingError> {
    let effective = genetic + lifetime + alpha * fast;
    let signed_credit = factor * eligibility;
    let delta =
        learning_rate * alpha * signed_credit - normalization_rate * signed_credit.abs() * post * post * effective;
    let next = fast + delta;
    finite(&[effective, delta, next])?;
    Ok(if learning_rate == 0.0 && normalization_rate == 0.0 { fast } else { next.clamp(min, max) })
}

fn decay(reference: f32, elapsed: u64) -> f32 {
    if elapsed == 0 || reference == 1. {
        1.
    } else if reference == 0. {
        0.
    } else if elapsed == 1 {
        reference
    } else {
        reference.powf((elapsed >> 32) as f32 * 4294967296. + (elapsed as u32) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::*;

    #[test]
    fn vnext_advance_staging_and_ungrounded_credit_rejection() {
        let cap = BrainCapacityClass::n2048();
        let g = BrainGenome::scaffold(0x7311, cap.id());
        let dev = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
        let source = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        let p = PhenotypeCompiler::compile_from_foundation_asset(
            &g,
            &cap,
            &dev,
            SensorProfile::GroundedObjectSlotsV1,
            &source,
        )
        .unwrap();
        let founder = CpuFoundationTrainer::new(
            p.clone(),
            source,
            crate::StageTrainableMask::from_synapse_indices(&p, &[17]).unwrap(),
            crate::AdamWConfig::default(),
        )
        .unwrap();
        let n = p.neuron_count() as usize;
        let effects = NeuralReceptorEffects {
            source_tick: Tick::new(8),
            source_chemistry_version: 1,
            interoceptive_gain: 1.,
            regional_excitability: 1.,
            projection_gain: 0.9,
            local_threshold_shift: 0.02,
            attention_gain: 1.,
            plasticity_appetitive: 0.2,
            plasticity_aversive: 0.1,
            structural_growth_gate: 0.,
            sleep_gate: 0.,
            consolidation_gate: 0.,
        };
        let initial = TrainingInitialState {
            activations: vec![0.1; n],
            activity_ema: vec![0.2; n],
            metabolic_load: vec![0.03; n],
            dendrites: Default::default(),
        };
        let mut routes = vec![true; p.projections().len()];
        routes[p.synapses()[0].route_index() as usize] = false;
        let context = TrainingReplayTick {
            encoded_inputs: vec![0.2; n],
            projection_gain: 1.,
            local_threshold_shift: 0.,
            microstep_count: 1,
            enabled_routes: routes,
            effective_weight_offsets: vec![0.; p.synapses().len()],
            structural_synapses: vec![],
            candidates: vec![
                crate::TrainingReplayCandidate {
                    memory_readout: None,
                    family: CandidateActionFamily::Inspect,
                    decoder_inputs: [0.2; 54],
                    innate_bias: 0.,
                },
                crate::TrainingReplayCandidate {
                    memory_readout: None,
                    family: CandidateActionFamily::Other,
                    decoder_inputs: [0.3; 54],
                    innate_bias: 0.,
                },
            ],
        };
        // The same sensory evidence and elapsed microsteps must be charged
        // differently when only one of two branches actually fired. Check
        // both sides of the consequence rollout's conflict threshold too.
        let evaluate = |gated_only_dendritic_atp, margin, gain| {
            let mut test_initial = initial.clone();
            test_initial.dendrites = DendriticBranchSet::new(
                [(-1., 944), (2., 945)]
                    .into_iter()
                    .map(|(threshold, target)| {
                        DendriticBranch::new(target, threshold, 2., vec![DendriticInputRef::new(12, 0.5).unwrap()])
                            .unwrap()
                    })
                    .collect(),
            )
            .unwrap();
            let mut state = CpuOrganismState::new(&p, OrganismId(7), test_initial).unwrap();
            let mut v = crate::VNextReplayContext {
                config: VNextNeuralConfig {
                    gated_only_dendritic_atp,
                    consequence_rollout_enabled: true,
                    ponder_conflict_margin: margin,
                    consequence_rollout_gain: gain,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut cue = context.clone();
            cue.candidates[0].innate_bias = 10.;
            state.advance_with_vnext(&founder, cue, &effects, Some(&mut v)).unwrap()
        };
        let active = evaluate(true, 0., 1.);
        let all = evaluate(false, 10000., 1.);
        assert_eq!((active.dendritic_work, all.dendritic_work), (2, 4));
        assert_eq!(active.candidate_logits, all.candidate_logits);
        let quiet = evaluate(true, 0.01, 1.);
        assert_eq!(quiet.candidate_logits, evaluate(true, 0., 0.).candidate_logits);
        assert_ne!(quiet.candidate_logits, active.candidate_logits);
        let mut ordinary = CpuOrganismState::new(&p, OrganismId(7), initial.clone()).unwrap();
        let mut routed = ordinary.clone();
        let init_kv = vec![0.25; alife_core::VNEXT_KV_LEN];
        let mut vnext = crate::VNextReplayContext {
            config: VNextNeuralConfig {
                kv_scratchpad_enabled: true,
                kv_write_gain: 0.,
                kv_decay: 0.5,
                ..Default::default()
            },
            sparse_edges: (0..104).map(|src| (src, 1024, 0.2)).collect(),
            initial_kv_scratchpad: init_kv.clone(),
        };
        ordinary.advance(&founder, context.clone(), &effects).unwrap();
        routed.advance_with_vnext(&founder, context.clone(), &effects, Some(&mut vnext)).unwrap();
        assert_ne!(ordinary.neural_state().activations[1024], routed.neural_state().activations[1024]);
        assert_ne!(vnext.initial_kv_scratchpad, init_kv);
        let mut state = CpuOrganismState::new(&p, OrganismId(7), initial.clone()).unwrap();
        state.checkpoint.last_decision_tick = Some(5);
        state.checkpoint.last_outcome_tick = Some(5);
        state.checkpoint.eligibility.fill(0.4);
        let out = state.advance(&founder, context.clone(), &effects).unwrap();
        assert!(state.checkpoint().is_err());
        let action = PpoJointAction {
            candidate_count: 2,
            representative_mask: 3,
            motor_masks: [0, 0, 0, 0, 1, 0],
            representative: 0,
            forced_slots: vec![Some(4), Some(3)],
            motor_candidates: [None, None, None, None, Some(0), None],
            old_joint_log_probability: -0.5,
            temperature: 1.,
        };
        let bundle = MotorCommandBundle::new(OrganismId(7), ExperienceSequenceId(9), Tick::new(8), vec![]).unwrap();
        let binding = CpuDecisionBinding {
            sequence_id: ExperienceSequenceId(9),
            frame_digest: PerceptionFrameDigest([1; 4]),
            action_id: ActionId(4),
            candidate_feature_digest: CandidateFeatureDigest([1; 2]),
            dispatch_generation: 1,
            active_activation_side: out.active_activation_side,
            joint_selection: JointActionSelectionV1::new(
                action.motor_candidates.map(|i| i.map_or(0, |i| i + 1)),
                &bundle,
            )
            .unwrap(),
        };
        state.stage_selection(&p, &action, binding, true).unwrap();
        let staged = state.pending.as_ref().unwrap().staged.as_ref().unwrap();
        let r0 = &p.plasticity_receptors()[p.synapses()[0].receptor_index() as usize];
        assert!((staged[0] - 0.4 * r0.eligibility_decay().powi(3)).abs() < 2e-6);

        // Ancillary Vocalize with zero emitted speech tokens must be omitted before
        // eligibility staging so neither ActionCandidate(Other) nor SpeechPayload gets
        // artificial credit, whereas active ancillary speech and explicit primary
        // Vocalize retain their exact respective eligibility rules.
        let mut silent_state = CpuOrganismState::new(&p, OrganismId(7), initial.clone()).unwrap();
        let mut active_state = CpuOrganismState::new(&p, OrganismId(7), initial.clone()).unwrap();
        let mut primary_silent_state = CpuOrganismState::new(&p, OrganismId(7), initial).unwrap();
        let silent_out = silent_state.advance(&founder, context.clone(), &effects).unwrap();
        let active_out = active_state.advance(&founder, context.clone(), &effects).unwrap();
        let primary_out = primary_silent_state.advance(&founder, context, &effects).unwrap();

        let make_binding = |action: &PpoJointAction, side: u8| CpuDecisionBinding {
            sequence_id: ExperienceSequenceId(10),
            frame_digest: PerceptionFrameDigest([2; 4]),
            action_id: ActionId(4),
            candidate_feature_digest: CandidateFeatureDigest([3; 2]),
            dispatch_generation: 1,
            active_activation_side: side,
            joint_selection: JointActionSelectionV1::new(
                action.motor_candidates.map(|i| i.map_or(0, |i| i + 1)),
                &bundle,
            )
            .unwrap(),
        };

        let mut ancillary_silent = PpoJointAction {
            candidate_count: 2,
            representative_mask: 0b11,
            motor_masks: [0, 0, 0, 0b10, 0b01, 0],
            representative: 0,
            forced_slots: vec![Some(4), Some(3)],
            motor_candidates: [None, None, None, Some(1), Some(0), None],
            old_joint_log_probability: -0.5,
            temperature: 1.,
        };
        let ancillary_active = ancillary_silent.clone();
        crate::cpu::omit_silent_ancillary_vocal(&mut ancillary_silent, None).unwrap();
        assert_eq!(ancillary_silent.motor_candidates[3], None);
        assert_eq!(ancillary_silent.motor_masks[3], 0);
        assert_eq!(ancillary_silent.old_joint_log_probability, -0.5);

        let speech = alife_core::SpeechMotorPayload::try_new(
            alife_core::SpeechActKind::Declare,
            vec![alife_core::LanguageTokenId::new(3).unwrap()],
            alife_core::Confidence::new(0.8).unwrap(),
        )
        .unwrap();
        let mut active_checked = ancillary_active.clone();
        crate::cpu::omit_silent_ancillary_vocal(&mut active_checked, Some(&speech)).unwrap();
        assert_eq!(active_checked.motor_candidates[3], Some(1));

        let mut primary_silent = PpoJointAction {
            candidate_count: 2,
            representative_mask: 0b11,
            motor_masks: [0, 0, 0, 0b10, 0b01, 0],
            representative: 1,
            forced_slots: vec![Some(4), Some(3)],
            motor_candidates: [None, None, None, Some(1), Some(0), None],
            old_joint_log_probability: -0.5,
            temperature: 1.,
        };
        crate::cpu::omit_silent_ancillary_vocal(&mut primary_silent, None).unwrap();
        assert_eq!(primary_silent.motor_candidates[3], Some(1), "primary Vocalize must never be omitted");

        silent_state
            .stage_selection(
                &p,
                &ancillary_silent,
                make_binding(&ancillary_silent, silent_out.active_activation_side),
                false,
            )
            .unwrap();
        active_state
            .stage_selection(
                &p,
                &active_checked,
                make_binding(&active_checked, active_out.active_activation_side),
                true,
            )
            .unwrap();
        primary_silent_state
            .stage_selection(
                &p,
                &primary_silent,
                make_binding(&primary_silent, primary_out.active_activation_side),
                false,
            )
            .unwrap();

        let silent_elig = silent_state.pending.as_ref().unwrap().staged.as_ref().unwrap();
        let active_elig = active_state.pending.as_ref().unwrap().staged.as_ref().unwrap();
        let primary_elig = primary_silent_state.pending.as_ref().unwrap().staged.as_ref().unwrap();
        let other_action_synapses: Vec<usize> = p
            .synapses()
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s.kind() {
                CompiledSynapseKind::Decoder(c)
                    if c.head() == DecoderHeadKind::ActionCandidate && c.family() == CandidateActionFamily::Other =>
                {
                    Some(i)
                }
                _ => None,
            })
            .collect();
        let speech_synapses: Vec<usize> = p
            .synapses()
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s.kind() {
                CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::SpeechPayload => Some(i),
                _ => None,
            })
            .collect();
        assert!(!other_action_synapses.is_empty());
        assert!(!speech_synapses.is_empty());
        assert!(other_action_synapses.iter().all(|&i| silent_elig[i] == 0.0));
        assert!(speech_synapses.iter().all(|&i| silent_elig[i] == 0.0));
        assert!(other_action_synapses.iter().any(|&i| active_elig[i] != 0.0));
        assert!(speech_synapses.iter().any(|&i| active_elig[i] != 0.0));
        assert!(other_action_synapses.iter().any(|&i| primary_elig[i] != 0.0));
        assert!(speech_synapses.iter().all(|&i| primary_elig[i] == 0.0));
    }

    #[test]
    fn waking_normalization_follows_signed_local_credit_magnitude() {
        for (factor, elig, expected) in [
            (0.0, 0.8, 0.4),
            (0.5, 0.0, 0.4),
            (-0.5, 0.0, 0.4),
            (0.5, 0.8, 0.39984),
            (-0.5, 0.8, 0.35984),
            (0.5, -0.8, 0.35984),
            (-0.5, -0.8, 0.39984),
        ] {
            let next = waking_fast_update(0.2, 0.3, 0.4, 0.5, 0.6, elig, 0.1, 0.2, factor, -1., 1.).unwrap();
            assert!((next - expected).abs() < 1e-7);
            if factor == 0.0 || elig == 0.0 {
                assert_eq!(next.to_bits(), 0.4_f32.to_bits());
            }
        }
    }
}
