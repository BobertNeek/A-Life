//! Unit and real-GPU parity tests for WGSL vNext forward/backward BPTT + framework mask loading.

use super::*;
use crate::StageTrainableMask;
use alife_core::{
    BrainCapacityClass, BrainGenome, CompiledSynapseKind, DecoderHeadKind, DevelopmentState,
    NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick,
};

#[cfg(feature = "gpu-tests")]
use crate::{
    TrainingInitialState, TrainingReplayCandidate, TrainingReplayTick, TrainingSequence,
    VNextReplayContext,
};
#[cfg(feature = "gpu-tests")]
use alife_core::{CandidateActionFamily, DendriticBranchSet, VNextNeuralConfig, VNEXT_KV_LEN};
#[cfg(all(feature = "gpu-tests", feature = "cpu-backend"))]
use alife_core::{DendriticBranch, DendriticInputRef};

fn build_test_n2048_phenotype() -> (BrainPhenotype, FoundationWeightAsset) {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0x564E_2048, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
    let native = PhenotypeCompiler::compile_testing_procedural_baseline(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let source = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
    let (phenotype, _) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, source.clone())
            .unwrap();
    (phenotype, source)
}

#[test]
fn framework_mask_v1_locks_protected_core_and_speech_synapses() {
    let (phenotype, _) = build_test_n2048_phenotype();
    let locked_idx = phenotype
        .synapses()
        .iter()
        .position(|s| matches!(s.kind(), CompiledSynapseKind::Recurrent) && s.target() == 1985)
        .unwrap_or(0);
    let mask_json = serde_json::json!({
        "schema": "qualia.framework_mask.v1",
        "revision": "R62",
        "protected_neurons": {
            "all_protected_ids": [1600, 1605, 1648, 1649, 1784, 1791, 1799, 1809, 1973]
        },
        "protected_decoder_edits": [
            { "index": locked_idx, "lock": "freeze" }
        ]
    })
    .to_string();

    let mask = StageTrainableMask::from_framework_mask_json(&phenotype, &mask_json).unwrap();
    assert!(mask.trainable_count() > 0);
    assert!(!mask.is_trainable(locked_idx));

    for (idx, syn) in phenotype.synapses().iter().enumerate() {
        if !mask.is_trainable(idx) {
            continue;
        }
        match syn.kind() {
            CompiledSynapseKind::Recurrent => {
                assert!(
                    ![1600, 1605, 1648, 1649, 1784, 1791, 1799, 1809, 1973].contains(&syn.target()),
                    "Protected recurrent target {} leaked into trainable mask!",
                    syn.target()
                );
                assert!(
                    !(1728..1744).contains(&syn.target()) && !(1840..1888).contains(&syn.target()),
                    "Idle/Other/Speech target {} leaked into trainable mask!",
                    syn.target()
                );
            }
            CompiledSynapseKind::Decoder(coord) => {
                assert_ne!(
                    coord.head(),
                    DecoderHeadKind::SpeechPayload,
                    "SpeechPayload decoder synapse leaked into trainable mask!"
                );
                assert!(
                    !(1728..1744).contains(&syn.source()) && !(1840..1888).contains(&syn.source()),
                    "Idle/Other/Speech decoder source {} leaked into trainable mask!",
                    syn.source()
                );
            }
        }
    }
}

#[test]
fn framework_mask_v1_unlock_approach_steer_preserves_motor_protected() {
    let (phenotype, _) = build_test_n2048_phenotype();
    let mask_json = serde_json::json!({
        "schema": "qualia.framework_mask.v1",
        "revision": "R62",
        "protected_neurons": {
            "motor_protected": [1784, 1791, 1799, 1809],
            "all_protected_ids": [1600, 1648, 1776, 1778, 1781, 1782, 1783, 1784, 1785, 1788, 1789, 1791, 1799, 1809]
        }
    })
    .to_string();

    let strict = StageTrainableMask::from_framework_mask_json(&phenotype, &mask_json).unwrap();
    let steer =
        StageTrainableMask::from_framework_mask_json_with_options(&phenotype, &mask_json, true)
            .unwrap();
    assert!(
        steer.trainable_count() > strict.trainable_count(),
        "unlock_approach_steer should unlock generic approach steering synapses"
    );

    for (idx, syn) in phenotype.synapses().iter().enumerate() {
        if !steer.is_trainable(idx) {
            continue;
        }
        match syn.kind() {
            CompiledSynapseKind::Recurrent => {
                assert!(
                    ![1600, 1648, 1781, 1784, 1785, 1791, 1799, 1809].contains(&syn.target()),
                    "Hard-locked or R62-semantic motor target {} leaked into steer mask!",
                    syn.target()
                );
            }
            CompiledSynapseKind::Decoder(coord) => {
                assert_ne!(coord.head(), DecoderHeadKind::SpeechPayload);
                assert!(
                    ![1781, 1784, 1785, 1791, 1799, 1809].contains(&syn.source()),
                    "Protected motor decoder source {} leaked into steer mask!",
                    syn.source()
                );
            }
        }
    }
}

#[cfg(all(feature = "gpu-tests", feature = "cpu-backend"))]
#[test]
fn wgsl_vnext_forward_and_bptt_gradients_match_cpu_and_finite_differences() {
    let (phenotype, source) = build_test_n2048_phenotype();
    let n = phenotype.neuron_count() as usize;

    // Enable ALL R62 vNext features simultaneously: ponder=6, inner speech, lexical mirror, KV scratchpad, sparse edges!
    let vnext_cfg = VNextNeuralConfig {
        gated_only_dendritic_atp: true,
        max_ponder_microsteps: 6,
        ponder_conflict_margin: 0.5,
        silent_inner_speech: true,
        inner_speech_gain: 0.15,
        kv_scratchpad_enabled: true,
        kv_decay: 0.988,
        kv_write_gain: 4.0,
        kv_read_gain: 0.8,
        kv_write_gate_neuron: 1648,
        kv_reset_gate_neuron: 1649,
        consequence_rollout_enabled: false,
        consequence_rollout_gain: 0.0,
        semantic_role_summary_enabled: false,
        semantic_role_gain: 0.0,
        lexical_mirror_enabled: true,
        lexical_mirror_gain: 0.25,
    };
    let sparse_edges = vec![
        (1664, 1793, 0.75_f32),
        (1665, 1797, -0.60_f32),
        (1864, 1793, 0.40_f32),
        (1632, 1600, 0.50_f32),
    ];
    let mut init_kv = vec![0.0_f32; VNEXT_KV_LEN];
    init_kv[0] = 0.25;
    init_kv[17] = -0.30;
    let vnext_ctx = VNextReplayContext {
        config: vnext_cfg,
        sparse_edges: sparse_edges.clone(),
        initial_kv_scratchpad: init_kv.clone(),
    };

    let dendrites = DendriticBranchSet::new(vec![DendriticBranch::new(
        1648,
        0.1,
        0.9,
        vec![DendriticInputRef::new(384, 0.8).unwrap()],
    )
    .unwrap()])
    .unwrap();

    // 3 ticks with mixed microstep counts (6, 5, 6) exercising ponder + multi-tick KV write -> read!
    let ticks_steps = [6_u32, 5, 6];
    let mut init_act = vec![0.0_f32; n];
    init_act[384] = 0.8;
    init_act[1600] = 0.6;
    init_act[1616] = 0.7;
    init_act[1632] = 0.5;
    init_act[1648] = 0.7;
    init_act[1856] = 0.85; // > 0.55 to fire lexical mirror!

    let ticks: Vec<TrainingReplayTick> = ticks_steps
        .iter()
        .enumerate()
        .map(|(t, &ms)| {
            let mut enc = vec![0.0_f32; n];
            enc[384 + (t % 4)] = 0.9;
            enc[1600] = 0.7;
            enc[1616] = 0.65;
            enc[1632] = 0.8;
            enc[1648] = if t == 0 { 0.95 } else { 0.45 }; // open KV write gate strongly at tick 0!
            enc[1649] = 0.0; // never reset
            enc[1856] = 0.9; // trigger lexical mirror > 0.55!
            enc[1664] = 0.2;
            TrainingReplayTick {
                encoded_inputs: enc,
                projection_gain: 0.9,
                local_threshold_shift: 0.01,
                microstep_count: ms,
                enabled_routes: vec![true; phenotype.projections().len()],
                effective_weight_offsets: vec![0.0; phenotype.synapses().len()],
                structural_synapses: Vec::new(),
                candidates: vec![
                    TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Avoid,
                        decoder_inputs: std::array::from_fn(|lane| {
                            if lane < 4 {
                                0.35 + 0.1 * lane as f32
                            } else {
                                0.05
                            }
                        }),
                        innate_bias: 0.02,
                    },
                    TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Approach,
                        decoder_inputs: std::array::from_fn(|lane| {
                            if lane < 4 {
                                0.25 - 0.05 * lane as f32
                            } else {
                                0.03
                            }
                        }),
                        innate_bias: -0.01,
                    },
                ],
            }
        })
        .collect();

    let sequence = TrainingSequence {
        phenotype_hash: phenotype.phenotype_hash(),
        initial: TrainingInitialState {
            activations: init_act,
            activity_ema: vec![0.1; n],
            metabolic_load: vec![0.05; n],
            dendrites,
        },
        ticks,
        burn_in_ticks: 0,
        memory_candidate_gain: phenotype
            .candidate_decoder()
            .memory_channel()
            .map_or(0.0, |c| c.max_candidate_gain()),
    };

    let stage_mask = StageTrainableMask::recurrent_only(&phenotype).unwrap();
    let mut trainer = FoundationTrainer::new_required(
        phenotype.clone(),
        source,
        stage_mask,
        AdamWConfig::default(),
    )
    .unwrap();
    trainer.set_vnext_context(Some(vnext_ctx.clone())).unwrap();

    // 1. Forward parity: WGSL GPU vs CPU `forward_with_vnext`!
    let gpu_eval = trainer.evaluate_replay(&sequence).unwrap();
    let gpu_kv = trainer.read_final_kv_scratchpad().unwrap();

    let graph = crate::cpu::replay::SparseGraph::new(&phenotype);
    let weights = trainer.read_weights().unwrap();
    let mut cpu_kv = init_kv.clone();
    let cpu_tape = graph
        .forward_with_vnext(
            &phenotype,
            &weights,
            &sequence,
            &vnext_cfg,
            &sparse_edges,
            &mut cpu_kv,
        )
        .unwrap();

    let mut max_logit_diff = 0.0_f32;
    for (g_row, c_row) in gpu_eval
        .candidate_logits
        .iter()
        .zip(&cpu_tape.evaluation.candidate_logits)
    {
        for (&g, &c) in g_row.iter().zip(c_row) {
            max_logit_diff = max_logit_diff.max((g - c).abs());
        }
    }
    let mut max_act_diff = 0.0_f32;
    for (g_row, c_row) in gpu_eval
        .final_activations
        .iter()
        .zip(&cpu_tape.evaluation.final_activations)
    {
        for (&g, &c) in g_row.iter().zip(c_row) {
            max_act_diff = max_act_diff.max((g - c).abs());
        }
    }
    let mut max_kv_diff = 0.0_f32;
    for (&g, &c) in gpu_kv.iter().zip(&cpu_kv) {
        max_kv_diff = max_kv_diff.max((g - c).abs());
    }
    assert!(
        max_logit_diff < 1.0e-4,
        "WGSL vs CPU vNext candidate logit diff too large: {max_logit_diff}"
    );
    assert!(
        max_act_diff < 1.0e-4,
        "WGSL vs CPU vNext final activation diff too large: {max_act_diff}"
    );
    assert!(
        max_kv_diff < 1.0e-4,
        "WGSL vs CPU vNext final KV scratchpad diff too large: {max_kv_diff}"
    );

    // 2. Backward BPTT parity: analytical WGSL gradients vs central finite differences!
    let adjoints = vec![vec![0.0_f32, 0.0], vec![0.4, -0.2], vec![1.0, -0.5]];
    let probe = trainer
        .probe_replay_gradients(&sequence, &adjoints)
        .unwrap();

    // Pick 6 recurrent synapses with largest analytical gradient magnitude (these flow through KV/mirror/sparse/decoder!)
    let mut ranked: Vec<(usize, f32)> = phenotype
        .synapses()
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(s.kind(), CompiledSynapseKind::Recurrent))
        .map(|(i, _)| (i, probe.gradients[i].abs()))
        .filter(|&(_, mag)| mag > 1.0e-4)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert!(
        !ranked.is_empty(),
        "Expected non-zero recurrent vNext gradients!"
    );

    let eps = 1.0e-3_f32;
    for &(syn_idx, _) in ranked.iter().take(6) {
        let mut w_plus = weights.clone();
        w_plus[syn_idx] += eps;
        let mut kv_p = init_kv.clone();
        let tape_p = graph
            .forward_with_vnext(
                &phenotype,
                &w_plus,
                &sequence,
                &vnext_cfg,
                &sparse_edges,
                &mut kv_p,
            )
            .unwrap();

        let mut w_minus = weights.clone();
        w_minus[syn_idx] -= eps;
        let mut kv_m = init_kv.clone();
        let tape_m = graph
            .forward_with_vnext(
                &phenotype,
                &w_minus,
                &sequence,
                &vnext_cfg,
                &sparse_edges,
                &mut kv_m,
            )
            .unwrap();

        let obj = |logits: &[Vec<f32>]| -> f64 {
            logits
                .iter()
                .zip(&adjoints)
                .map(|(l_row, a_row)| {
                    l_row
                        .iter()
                        .zip(a_row)
                        .map(|(&l, &a)| f64::from(l) * f64::from(a))
                        .sum::<f64>()
                })
                .sum()
        };
        let fd = ((obj(&tape_p.evaluation.candidate_logits)
            - obj(&tape_m.evaluation.candidate_logits))
            / (2.0 * f64::from(eps))) as f32;
        let analytic = probe.gradients[syn_idx];
        let abs_err = (analytic - fd).abs();
        let rel_err = abs_err / analytic.abs().max(fd.abs()).max(1.0e-3);
        assert!(
            abs_err < 5.0e-3 || rel_err < 2.5e-2,
            "vNext BPTT gradient mismatch on synapse {syn_idx}: analytic={analytic}, fd={fd}, abs_err={abs_err}, rel_err={rel_err}"
        );
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn wgsl_batched_vnext_ppo_matches_serial_and_keeps_framework_mask() {
    use crate::{
        train_recurrent_ppo_batched, PpoBatch, PpoBoundary, PpoConfig, PpoJointAction,
        PpoTrainingState, PpoTrainingWindow, PpoTransition,
    };

    let (phenotype, source) = build_test_n2048_phenotype();
    let n = phenotype.neuron_count() as usize;

    // Realistic R62 framework mask locking core, KV gates, speech, idle, other, and motor_protected!
    let mask_json = serde_json::json!({
        "schema": "qualia.framework_mask.v1",
        "revision": "R62",
        "protected_neurons": {
            "all_protected_ids": [1600, 1601, 1605, 1648, 1649, 1784, 1791, 1799, 1809, 1973]
        }
    })
    .to_string();
    let stage_mask = StageTrainableMask::from_framework_mask_json(&phenotype, &mask_json).unwrap();

    let vnext_cfg = VNextNeuralConfig {
        gated_only_dendritic_atp: true,
        max_ponder_microsteps: 6,
        ponder_conflict_margin: 0.5,
        silent_inner_speech: true,
        inner_speech_gain: 0.15,
        kv_scratchpad_enabled: true,
        kv_decay: 0.988,
        kv_write_gain: 4.0,
        kv_read_gain: 0.8,
        kv_write_gate_neuron: 1648,
        kv_reset_gate_neuron: 1649,
        consequence_rollout_enabled: false,
        consequence_rollout_gain: 0.0,
        semantic_role_summary_enabled: false,
        semantic_role_gain: 0.0,
        lexical_mirror_enabled: true,
        lexical_mirror_gain: 0.25,
    };
    let vnext_ctx = VNextReplayContext {
        config: vnext_cfg,
        sparse_edges: vec![(1664, 1793, 0.75), (1665, 1797, -0.60)],
        initial_kv_scratchpad: vec![0.0; VNEXT_KV_LEN],
    };

    let ticks: Vec<TrainingReplayTick> = (0..3)
        .map(|t| {
            let mut enc = vec![0.0_f32; n];
            enc[384 + t] = 0.85;
            enc[1600] = 0.7;
            enc[1616] = 0.65;
            enc[1632] = 0.8;
            enc[1648] = 0.9;
            enc[1856] = 0.85;
            TrainingReplayTick {
                encoded_inputs: enc,
                projection_gain: 0.9,
                local_threshold_shift: 0.0,
                microstep_count: 6,
                enabled_routes: vec![true; phenotype.projections().len()],
                effective_weight_offsets: vec![0.0; phenotype.synapses().len()],
                structural_synapses: Vec::new(),
                candidates: vec![
                    TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Avoid,
                        decoder_inputs: std::array::from_fn(|l| if l < 4 { 0.3 } else { 0.0 }),
                        innate_bias: 0.0,
                    },
                    TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Ingest,
                        decoder_inputs: std::array::from_fn(|l| if l < 4 { 0.2 } else { 0.0 }),
                        innate_bias: 0.0,
                    },
                ],
            }
        })
        .collect();
    let sequence = TrainingSequence {
        phenotype_hash: phenotype.phenotype_hash(),
        initial: TrainingInitialState {
            activations: vec![0.1; n],
            activity_ema: vec![0.1; n],
            metabolic_load: vec![0.05; n],
            dendrites: DendriticBranchSet::default(),
        },
        ticks,
        burn_in_ticks: 0,
        memory_candidate_gain: phenotype
            .candidate_decoder()
            .memory_channel()
            .map_or(0.0, |c| c.max_candidate_gain()),
    };

    let mut trainer = FoundationTrainer::new_required(
        phenotype.clone(),
        source,
        stage_mask.clone(),
        AdamWConfig {
            learning_rate: 1.0e-3,
            ..AdamWConfig::default()
        },
    )
    .unwrap();
    let mut shorter = sequence.clone();
    shorter.ticks.truncate(2);
    shorter.ticks[0].encoded_inputs[384] = 0.35;
    let kvs = [
        vnext_ctx.initial_kv_scratchpad.as_slice(),
        &[0.15; VNEXT_KV_LEN],
    ];
    let config = PpoConfig {
        epochs: 1,
        temperature: 1.0,
        ..PpoConfig::default()
    };
    let windows = [sequence, shorter]
        .into_iter()
        .zip(kvs)
        .enumerate()
        .map(|(room, (sequence, kv))| {
            let mut context = vnext_ctx.clone();
            context.initial_kv_scratchpad = kv.to_vec();
            trainer.set_vnext_context(Some(context)).unwrap();
            let logits = trainer.evaluate_replay(&sequence).unwrap().candidate_logits;
            let transitions = logits
                .iter()
                .enumerate()
                .map(|(tick, logits)| {
                    let max_logit = logits[0].max(logits[1]);
                    let log_z = max_logit
                        + ((logits[0] - max_logit).exp() + (logits[1] - max_logit).exp()).ln();
                    let chosen = (tick % 2) as u16;
                    let mut motor_candidates = [None; 6];
                    motor_candidates[if chosen == 0 { 0 } else { 2 }] = Some(chosen);
                    PpoTransition {
                        policy_version: 1,
                        trajectory_id: room as u64,
                        step: tick as u64,
                        action: PpoJointAction {
                            candidate_count: 2,
                            representative_mask: 0b11,
                            motor_masks: [0; 6],
                            representative: chosen,
                            forced_slots: vec![Some(0), Some(2)],
                            motor_candidates,
                            old_joint_log_probability: logits[usize::from(chosen)] - log_z,
                            temperature: config.temperature,
                        },
                        reward: if chosen == 0 { 1.0 } else { -0.5 },
                        old_value: 0.0,
                        next_value: 0.0,
                        elapsed_seconds: 0.25,
                        boundary: if tick + 1 == sequence.ticks.len() {
                            PpoBoundary::Terminated
                        } else {
                            PpoBoundary::Continuing
                        },
                    }
                })
                .collect();
            PpoTrainingWindow {
                speech_targets: vec![None; sequence.ticks.len()],
                sequence,
                batch: PpoBatch::from_rollout(1, transitions, config).unwrap(),
                auxiliary: None,
            }
        })
        .collect::<Vec<_>>();

    trainer.set_vnext_context(Some(vnext_ctx.clone())).unwrap();
    let before = trainer.checkpoint().unwrap();
    let mut serial = PpoTrainingState::default();
    train_recurrent_ppo_batched(&mut trainer, &mut serial, &windows, 2, &kvs, 1, config, 1)
        .unwrap();
    let serial_actor = trainer.checkpoint().unwrap();
    let serial_value = serial.checkpoint(trainer.session()).unwrap();

    trainer.restore_checkpoint(&before).unwrap();
    let mut batched = PpoTrainingState::default();
    let seqs = windows
        .iter()
        .map(|window| &window.sequence)
        .collect::<Vec<_>>();
    assert_eq!(trainer.replay_batch_size(&seqs, 2).unwrap(), 2);
    let receipt =
        train_recurrent_ppo_batched(&mut trainer, &mut batched, &windows, 2, &kvs, 2, config, 1)
            .unwrap();
    assert_eq!(receipt.completed_epochs, 1);
    assert_eq!(receipt.actor_optimizer_step, 1);
    assert_eq!(receipt.value_optimizer_step, 1);
    assert!(!receipt.stopped_for_kl);

    let ckpt_after = trainer.checkpoint().unwrap();
    let batched_value = batched.checkpoint(trainer.session()).unwrap();
    let assert_close = |label: &str, actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() <= 2e-6, "{label}[{i}]: batch={a}, serial={b}");
        }
    };
    assert_close("actor weights", &ckpt_after.weights, &serial_actor.weights);
    assert_close(
        "actor first moment",
        &ckpt_after.first_moment,
        &serial_actor.first_moment,
    );
    assert_close(
        "actor second moment",
        &ckpt_after.second_moment,
        &serial_actor.second_moment,
    );
    assert_eq!(ckpt_after.update_ages, serial_actor.update_ages);
    assert_close(
        "value head and moments",
        &batched_value.parameters,
        &serial_value.parameters,
    );

    let batched_predictions = batched
        .predict_values_batch(&mut trainer, &seqs, &kvs)
        .unwrap();
    let mut serial_predictions = Vec::new();
    for (sequence, kv) in seqs.iter().zip(kvs) {
        let mut context = vnext_ctx.clone();
        context.initial_kv_scratchpad = kv.to_vec();
        trainer.set_vnext_context(Some(context)).unwrap();
        serial_predictions.extend(batched.predict_values(&mut trainer, sequence).unwrap());
    }
    assert_close(
        "value predictions",
        &batched_predictions,
        &serial_predictions,
    );

    let mut changed_trainable = 0_usize;
    for (idx, &before) in before.weights.iter().enumerate() {
        if !stage_mask.is_trainable(idx) {
            assert_eq!(
                ckpt_after.weights[idx].to_bits(),
                before.to_bits(),
                "FRAMEWORK MASK VIOLATION: protected synapse {idx} mutated during WGSL vNext PPO!"
            );
            assert_eq!(
                ckpt_after.update_ages[idx], 0,
                "Protected synapse {idx} update_age incremented!"
            );
        } else if ckpt_after.weights[idx].to_bits() != before.to_bits() {
            changed_trainable += 1;
            assert_eq!(ckpt_after.update_ages[idx], 1);
        }
    }
    assert!(
        changed_trainable > 0,
        "Expected WGSL vNext PPO to update plastic-reserve synapses!"
    );
}
