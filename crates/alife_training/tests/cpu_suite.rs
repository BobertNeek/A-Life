#![cfg(feature = "cpu-backend")]
//! Consolidated CPU backend integration suite (replay/BPTT/PPO/critic/Adam/CadenceCSR/collect-only/
//! canonical collector/shards/cooperative round, plus GPU differential parity under `gpu-tests`).

use alife_core::*;
use alife_runtime::canonical_preparation::foundation_construction_development;
use alife_training::{cpu::*, *};
use alife_world::*;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "alife-cpu-suite-{tag}-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn near(a: f32, b: f32, abs: f32, rel: f32) {
    assert!((a - b).abs() <= abs + rel * a.abs().max(b.abs()), "{a} != {b}");
}

fn n2048_fixture() -> (BrainPhenotype, FoundationWeightAsset) {
    n2048_fixture_with_allocation(Default::default())
}
fn n2048_fixture_with_allocation(
    allocation: alife_core::NeuralAllocationV1,
) -> (BrainPhenotype, FoundationWeightAsset) {
    let cap = BrainCapacityClass::n2048();
    let mut genome = BrainGenome::scaffold(0x7A11, cap.id());
    genome.neural_allocation = allocation;
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
    let source = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let p = PhenotypeCompiler::compile_from_foundation_asset(
        &genome,
        &cap,
        &dev,
        SensorProfile::GroundedObjectSlotsV1,
        &source,
    )
    .unwrap();
    (p, source)
}

fn full_trainer(p: &BrainPhenotype, source: &FoundationWeightAsset) -> CpuFoundationTrainer {
    CpuFoundationTrainer::new(p.clone(), source.clone(), StageTrainableMask::all(p).unwrap(), AdamWConfig::default())
        .unwrap()
}

fn value_head(trainer: &CpuFoundationTrainer) -> CpuValueHead {
    let feature_count = trainer.phenotype().neuron_count();
    CpuValueHead::from_checkpoint(PpoValueHeadCheckpoint {
        feature_count,
        optimizer_step: 0,
        parameters: vec![0.; 3 * (feature_count as usize + 1)],
        last_updated_policy_version: None,
    })
    .unwrap()
}

fn sample_sequence(p: &BrainPhenotype, ticks: usize, burn_in: usize) -> TrainingSequence {
    let n = p.neuron_count() as usize;
    let mut inputs = [0.; 54];
    for (i, v) in inputs.iter_mut().enumerate() {
        *v = 0.03 * (i % 5) as f32;
    }
    let candidates = [CandidateActionFamily::Approach, CandidateActionFamily::Ingest, CandidateActionFamily::Idle]
        .into_iter()
        .map(|family| TrainingReplayCandidate {
            memory_readout: None,
            family,
            decoder_inputs: inputs,
            innate_bias: 0.04,
        })
        .collect();
    let tick = TrainingReplayTick {
        encoded_inputs: (0..n).map(|i| (i % 11) as f32 * 0.015).collect(),
        projection_gain: 0.85,
        local_threshold_shift: 0.017,
        microstep_count: u32::from(p.microstep_count()),
        enabled_routes: vec![true; p.projections().len()],
        effective_weight_offsets: (0..p.synapses().len()).map(|i| (i % 7) as f32 * 0.002).collect(),
        structural_synapses: vec![],
        candidates,
    };
    TrainingSequence {
        phenotype_hash: p.phenotype_hash(),
        initial: TrainingInitialState {
            activations: (0..n).map(|i| 0.1 + (i % 7) as f32 * 0.01).collect(),
            activity_ema: vec![0.2; n],
            metabolic_load: vec![0.03; n],
            dendrites: DendriticBranchSet::new(vec![DendriticBranch::new(
                35,
                0.02,
                0.4,
                vec![DendriticInputRef::new(6, 0.8).unwrap()],
            )
            .unwrap()])
            .unwrap(),
        },
        ticks: vec![tick; ticks],
        burn_in_ticks: burn_in,
        memory_candidate_gain: p.candidate_decoder().memory_channel().map_or(0., |m| m.max_candidate_gain()),
    }
}

fn host_fixture(atp: Option<f32>) -> (CpuCanonicalHost, CpuFoundationTrainer, PhenotypeCompilerInputs) {
    let builtin = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let mut cfg = CanonicalNewGameConfig::phase3(0x7A1123, 1).unwrap();
    cfg.brain_class = BrainScaleTier::Standard2048;
    let game = create_canonical_new_game_with_n2048_candidate(&cfg, &builtin).unwrap();
    let record = game.world.organism_registry().iter().next().unwrap();
    let genome = &record.phenotype().brain_genome;
    let cap = BrainCapacityClass::n2048();
    let dev = foundation_construction_development(
        genome,
        &cap,
        &record.phenotype().development_state_at(Tick::ZERO).unwrap(),
    )
    .unwrap();
    let base = PhenotypeCompiler::compile(genome, &cap, &dev, cfg.sensor_profile).unwrap();
    let asset = FoundationWeightAsset::from_trained_weights(
        &base,
        base.synapses().iter().map(|s| s.genetic_weight()).collect(),
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let (p, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome.clone(), dev, asset.clone()).unwrap();
    let mut game = create_canonical_new_game_with_n2048_candidate(&cfg, &asset).unwrap();
    if let Some(atp) = atp {
        let rec = game.world.organism_registry().iter().next().unwrap();
        let mut chem = *rec.biochemistry();
        chem.homeostasis.drives.brain_atp = atp;
        let replacement = WorldOrganismRecord::new(
            rec.organism_id(),
            rec.world_entity_id(),
            rec.genome().clone(),
            rec.phenotype().clone(),
            chem,
            rec.birth_tick(),
        )
        .unwrap();
        game.world.replace_organism_record_exact(replacement).unwrap();
    }
    let trainer = full_trainer(&p, &asset);
    let host = CpuCanonicalHost::new_cohort(game, &trainer, 42).unwrap();
    (host, trainer, inputs)
}

#[test]
fn cpu_replay_bptt_speech_and_structural_match_finite_differences() {
    let (p, s) = n2048_fixture();
    let t = full_trainer(&p, &s);
    assert_eq!(t.hardware_receipt().backend, "native-cpu");

    // 1. Recurrent formula check (leak, metabolic, EMA, dendrite).
    let mut q1 = sample_sequence(&p, 1, 0);
    q1.ticks[0].enabled_routes.fill(false);
    q1.ticks[0].microstep_count = 1;
    let r = t.evaluate_replay(&q1).unwrap();
    let d35 = &p.neuron_dynamics()[35];
    let dend = (q1.initial.activations[6] * 0.8 - 0.02).max(0.).tanh() * 0.4;
    let x = d35.bias() + q1.ticks[0].encoded_inputs[35] + 0.85 * dend - d35.homeostatic_gain() * 0.03 - 0.017;
    let act = match d35.activation().raw() {
        0 => x,
        1 => x.max(0.),
        2 => x.tanh(),
        3 => 1. / (1. + (-x).exp()),
        _ => panic!(),
    };
    let out = (1. - d35.leak()) * q1.initial.activations[35] + d35.leak() * act;
    near(r.final_activations[0][35], out, 2e-6, 2e-5);

    // 2. BPTT with burn-in + structural synapse matches finite differences.
    let mut q = sample_sequence(&p, 3, 1);
    let structural = TrainingFrozenSynapse {
        source: 6,
        target: 35,
        route: 0,
        cadence: u32::from(p.projections()[0].update_cadence().raw()),
        effective_weight: 0.25,
    };
    for tick in &mut q.ticks {
        tick.structural_synapses.push(structural);
    }
    let adjoints = vec![vec![0.3, -0.2, 0.1], vec![0.1, 0.2, -0.3]];
    let speech = vec![
        None,
        Some(ReplaySpeechTarget {
            token: Some(8),
            continuation: [1, 0, 0, 0, 0],
            act: SpeechActKind::Request,
            weight: 1.0,
        }),
        Some(ReplaySpeechTarget { token: None, continuation: [0; 5], act: SpeechActKind::Declare, weight: 1.0 }),
    ];
    let analytic = t.probe_replay_gradients_with_speech(&q, &adjoints, &speech).unwrap();
    // Burn-in is detached. Hold its output constant while perturbing the trainable suffix.
    let eval = t.evaluate_replay(&q).unwrap();
    q.initial.activations = eval.final_activations[0].clone();
    q.initial.metabolic_load = eval.final_metabolic_load[0].clone();
    q.initial.activity_ema = eval.final_activity_ema[0].clone();
    q.ticks.remove(0);
    q.burn_in_ticks = 0;
    let eps = 1.0e-3_f32;
    for head in [None, Some(DecoderHeadKind::ActionCandidate), Some(DecoderHeadKind::SpeechPayload)] {
        let id = p
            .synapses()
            .iter()
            .enumerate()
            .filter_map(|(i, edge)| {
                let actual = match edge.kind() {
                    CompiledSynapseKind::Decoder(c) => Some(c.head()),
                    CompiledSynapseKind::Recurrent => None,
                };
                (actual == head).then_some(i)
            })
            .max_by(|&a, &b| analytic.gradients[a].abs().total_cmp(&analytic.gradients[b].abs()))
            .unwrap();
        assert!(analytic.gradients[id].abs() > 1e-6, "inactive {head:?} gradient");
        let objective = |delta| {
            let mut c = t.checkpoint();
            c.weights[id] += delta;
            let shifted = CpuFoundationTrainer::from_checkpoint(p.clone(), s.clone(), c).unwrap();
            shifted.probe_replay_gradients_with_speech(&q, &adjoints, &speech[1..]).unwrap().objective
        };
        let fd = ((objective(eps) - objective(-eps)) / (2.0 * f64::from(eps))) as f32;
        near(analytic.gradients[id], fd, 5e-3, 2e-2);
    }
}

#[test]
fn cpu_ppo_imitation_and_critic_residual_match_numerical_objectives() {
    let logits = [0.6_f32, -0.3, 0.2, 0.9];
    let action = PpoJointAction {
        candidate_count: 4,
        representative_mask: 0b1111,
        motor_masks: [0b0011, 0b0100, 0, 0, 0b1000, 0],
        representative: 1,
        forced_slots: vec![Some(0), Some(0), Some(1), Some(4)],
        motor_candidates: [Some(1), Some(2), None, None, Some(3), None],
        old_joint_log_probability: -1.4,
        temperature: 0.8,
    };
    let cfg = PpoConfig { temperature: 0.8, ..Default::default() };
    let base = cpu_ppo_objective(&logits, &action, 1.25, cfg).unwrap();
    let eps = 1e-3_f32;
    for i in 0..4 {
        let mut up = logits;
        let mut dn = logits;
        up[i] += eps;
        dn[i] -= eps;
        let ou = cpu_ppo_objective(&up, &action, 1.25, cfg).unwrap();
        let od = cpu_ppo_objective(&dn, &action, 1.25, cfg).unwrap();
        let fd = ((ou.policy_loss - cfg.entropy_coefficient * ou.entropy)
            - (od.policy_loss - cfg.entropy_coefficient * od.entropy))
            / (2. * eps);
        near(base.logit_gradients[i], fd, 2e-3, 1e-2);
    }
    // Imitation objective marginalizes representative overrides.
    let ex = ImitationExample {
        candidate_count: 3,
        representative_mask: 0b111,
        motor_masks: [0b001, 0, 0b110, 0, 0, 0],
        forced_slots: vec![Some(0), Some(2), Some(2)],
        target: ImitationTarget { representative: None, motors: [None, None, Some(0b010), None, None, None] },
    };
    let im = cpu_imitation_objective(&logits[..3], &ex, 1.0, 0.5).unwrap();
    let accepted = 1. / (1. + (logits[2] - logits[1]).exp());
    near(im.loss, -0.5 * accepted.ln(), 1e-6, 1e-5);
    near(im.logit_gradients[0], 0., 1e-6, 1e-5);
    near(im.logit_gradients[1], -0.5 * (1. - accepted), 1e-6, 1e-5);
    near(im.logit_gradients[2], -im.logit_gradients[1], 1e-6, 1e-5);

    // Critic residual Adam differentiates next state and bias.
    let mut value = CpuValueHead::from_checkpoint(PpoValueHeadCheckpoint {
        feature_count: 2,
        optimizer_step: 0,
        parameters: vec![0.1, -0.2, 0.05, 0., 0., 0., 0., 0., 0.],
        last_updated_policy_version: None,
    })
    .unwrap();
    let before = value.checkpoint();
    value
        .residual_step(
            &[vec![0.5, -0.3], vec![-0.4, 0.8]],
            &[CriticResidualRow { current: 0, next: 1, reward: 0.7, discount: 0.9 }],
            AdamWConfig::default(),
            1.0,
            1,
        )
        .unwrap();
    let after = value.checkpoint();
    assert_eq!(after.optimizer_step, 1);
    assert_ne!(after.parameters[..3], before.parameters[..3]);
}

fn rebind_fresh_cohort_retains_native_optimizer_state() {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0x7411, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
    let base = PhenotypeCompiler::compile_testing_procedural_baseline(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let source = FoundationWeightAsset::from_phenotype_for_genetic_birth(&base).unwrap();
    let (p, _) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome.clone(), development.clone(), source.clone())
            .unwrap();
    let mut t = full_trainer(&p, &source);
    let mut gradients = vec![0.; p.synapses().len()];
    gradients[17] = 0.2;
    t.apply_gradients(&gradients).unwrap();
    let before = t.checkpoint();
    let asset = t.export_candidate(alife_core::TrainingStageManifest::new(1, 1, 1)).unwrap();
    let (next, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, asset.clone()).unwrap();
    t.rebind_for_next_cohort(next.clone(), asset.clone()).unwrap();
    let after = t.checkpoint();
    assert_eq!(after.weights, before.weights);
    assert_eq!(after.first_moment, before.first_moment);
    assert_eq!(after.second_moment, before.second_moment);
    assert_eq!(after.update_ages, before.update_ages);
    assert_eq!(after.optimizer_step, before.optimizer_step);
    assert_eq!(after.stage_mask, before.stage_mask);
    assert_eq!(after.source_foundation_digest, asset.digest());
    assert_eq!(after.phenotype_hash, next.phenotype_hash());
}

fn motor_policy_fixture(v3: bool) -> (BrainPhenotype, FoundationWeightAsset, usize) {
    let g = BrainGenome::scaffold(0x2048_2026, BrainCapacityClass::N2048_ID);
    let d = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    let compile = if v3 {
        PhenotypeCompiler::compile_n2048_signed_motor_v3_graph
    } else {
        PhenotypeCompiler::compile_n2048_anchored_v2_graph
    };
    let (p, _) = compile(g.clone(), d.clone(), SensorProfile::GroundedObjectSlotsV1).unwrap();
    let i = p
        .synapses()
        .iter()
        .position(|s| {
            s.kind() == CompiledSynapseKind::Recurrent
                && p.projections()[s.route_index() as usize].projection_type()
                    == alife_core::ProjectionType::MotorProposal
        })
        .unwrap();
    let mut weights = p.synapses().iter().map(|s| s.genetic_weight()).collect::<Vec<_>>();
    weights[i] = 0.00001;
    let a = FoundationWeightAsset::from_trained_weights(&p, weights, alife_core::TrainingStageManifest::bootstrap())
        .unwrap();
    let (p, _) = PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(g, d, a.clone()).unwrap();
    (p, a, i)
}

#[test]
fn cpu_checkpoint_rebind_and_signed_adam_preserve_moments_and_integer_ages() {
    rebind_fresh_cohort_retains_native_optimizer_state();
    let mut results = Vec::new();
    for v3 in [false, true] {
        let (p, a, i) = motor_policy_fixture(v3);
        let mask = StageTrainableMask::from_synapse_indices(&p, &[i as u32]).unwrap();
        let mut t = CpuFoundationTrainer::new(p.clone(), a.clone(), mask, AdamWConfig::default()).unwrap();
        let mut c = t.checkpoint();
        c.optimizer_step = 16_777_219;
        for j in 0..c.weights.len() {
            c.update_ages[j] = if j == i { 16_777_217 } else { 7 };
            c.first_moment[j] = 0.05;
            c.second_moment[j] = 0.1;
        }
        t.restore_checkpoint(c.clone()).unwrap();
        let mut gradients = vec![0.; p.synapses().len()];
        gradients[i] = 1.;
        t.apply_gradients(&gradients).unwrap();
        let next = t.checkpoint();
        assert_eq!(next.update_ages[i], 16_777_218);
        assert_eq!(next.optimizer_step, 16_777_220);
        assert_eq!(next.weights[i] < 0., v3);
        for j in 0..c.weights.len() {
            if j != i {
                assert_eq!(next.weights[j].to_bits(), c.weights[j].to_bits());
                assert_eq!(next.first_moment[j].to_bits(), c.first_moment[j].to_bits());
                assert_eq!(next.second_moment[j].to_bits(), c.second_moment[j].to_bits());
                assert_eq!(next.update_ages[j], c.update_ages[j]);
            }
        }
        let bytes = serde_json::to_vec(&next).unwrap();
        let restored = serde_json::from_slice(&bytes).unwrap();
        let mut resumed = CpuFoundationTrainer::from_checkpoint(p, a, restored).unwrap();
        t.apply_gradients(&gradients).unwrap();
        resumed.apply_gradients(&gradients).unwrap();
        assert_eq!(t.checkpoint(), resumed.checkpoint());
        if v3 {
            let exported = t.export_candidate(alife_core::TrainingStageManifest::bootstrap()).unwrap();
            assert!(exported.is_n2048_signed_motor_v3());
            let g = BrainGenome::scaffold(0x2048_2026, BrainCapacityClass::N2048_ID);
            let d = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
            let (bound, _) =
                PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(g, d, exported).unwrap();
            assert_eq!(bound.synapses()[i].genetic_weight().to_bits(), t.weights()[i].to_bits());
        }
        results.push((next.first_moment[i].to_bits(), next.second_moment[i].to_bits(), next.update_ages[i]));
        let mut overflow = t.checkpoint();
        overflow.optimizer_step = u32::MAX;
        overflow.update_ages[i] = u32::MAX;
        t.restore_checkpoint(overflow.clone()).unwrap();
        assert!(t.apply_gradients(&gradients).is_err());
        assert_eq!(t.checkpoint(), overflow);
    }
    assert_eq!(results[0], results[1]);
}

#[test]
fn cpu_cohort_updates_native_optimizers_and_rejects_stale_policy() {
    let (mut host, mut trainer, _) = host_fixture(None);
    let mut value = value_head(&trainer);
    let mut decisions = Vec::new();
    for _ in 0..4 {
        decisions.extend(host.step(&trainer, 0.9).unwrap().decisions);
    }
    let record = host.world().organism_registry().iter().next().unwrap();
    let cfg = PpoConfig { temperature: 0.9, epochs: 1, ..Default::default() };
    let windows = cpu_training_windows(&decisions, None, &trainer, &value, record.phenotype(), 1, cfg, 4, 1).unwrap();
    let initial = trainer.checkpoint();
    // A bad second window must be caught before applying the first minibatch.
    let load = |i| {
        let mut w = windows[0].actor.clone();
        if i == 1 {
            w.speech_targets.clear();
        }
        Ok(w)
    };
    assert!(train_cpu_ppo_cohort(&mut trainer, &mut value, 2, 1, load, cfg, 1).is_err());
    assert_eq!(trainer.checkpoint(), initial);
    assert_eq!(value.checkpoint(), value_head(&trainer).checkpoint());
    let ordinary = train_cpu_ppo_cohort(&mut trainer, &mut value, 1, 1, load, cfg, 1).unwrap();
    assert_eq!((ordinary.completed_epochs, ordinary.actor_optimizer_step, ordinary.value_optimizer_step), (1, 1, 1));
    trainer.restore_checkpoint(initial).unwrap();
    value = value_head(&trainer);
    let receipt =
        train_cpu_residual_cohort(&mut trainer, &mut value, windows.len(), 2, |i| Ok(windows[i].clone()), cfg, 1)
            .unwrap();
    assert_eq!(receipt.completed_epochs, 1);
    assert_eq!(trainer.optimizer_step(), 1);
    assert_eq!(value.checkpoint().optimizer_step, 1);
    // Replaying the same policy version must be rejected as stale.
    assert!(train_cpu_residual_cohort(&mut trainer, &mut value, windows.len(), 2, |i| Ok(windows[i].clone()), cfg, 1)
        .is_err());
}

#[test]
fn cpu_cadence_csr_opt_in_matches_reference_and_adam() {
    let (p, s) = n2048_fixture();
    for variant in [0, 3] {
        let mut ref_t = full_trainer(&p, &s);
        let mut csr_t = full_trainer(&p, &s);
        assert_eq!(csr_t.replay_execution(), CpuReplayExecution::Reference);
        csr_t.set_replay_execution(CpuReplayExecution::CadenceCsr);
        let mut q = sample_sequence(&p, 4, variant % 2);
        if variant == 3 {
            q.ticks[1].microstep_count = 1;
            q.ticks[2].enabled_routes[0] = false;
        }
        let adj: Vec<Vec<f32>> = q.ticks[q.burn_in_ticks..].iter().map(|t| vec![0.1; t.candidates.len()]).collect();
        assert_eq!(
            ref_t.evaluate_replay(&q).unwrap().candidate_logits,
            csr_t.evaluate_replay(&q).unwrap().candidate_logits
        );
        let rg = ref_t.probe_replay_gradients(&q, &adj).unwrap();
        let cg = csr_t.probe_replay_gradients(&q, &adj).unwrap();
        assert_eq!(rg.objective.to_bits(), cg.objective.to_bits());
        assert_eq!(
            rg.gradients.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            cg.gradients.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        ref_t.apply_gradients(&rg.gradients).unwrap();
        csr_t.apply_gradients(&cg.gradients).unwrap();
        assert_eq!(serde_json::to_vec(&ref_t.checkpoint()).unwrap(), serde_json::to_vec(&csr_t.checkpoint()).unwrap());
    }
}

#[test]
fn cpu_collect_only_roundtrips_recovery_without_optimizer_updates() {
    let root = TempDir::new("collect-only");
    let seed = 0x62_1101;
    let output = root.join("collection");
    let collection = collect_cpu_episode(
        CpuContinuationConfig {
            previous: None,
            output: output.clone(),
            seed,
            ticks: 5,
            temperature: 0.9,
            fixture: true,
        },
        &mut DefaultCpuEpisode,
    )
    .unwrap();
    let actor = collection.actor_checkpoint();
    let critic = collection.value_checkpoint();
    assert_eq!(actor.optimizer_step, 0);
    assert_eq!(critic.optimizer_step, 0);
    assert!(!output.join("cpu-cycle.json").exists());
    let ckpt = collection.host_checkpoint().unwrap();
    assert_eq!(read_cpu_private_checkpoint_bytes(&output, u64::MAX).unwrap(), serde_json::to_vec(&ckpt).unwrap());
    let inputs = collection.compiler_inputs().clone();
    let phenotype = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
    let trainer = CpuFoundationTrainer::from_checkpoint(
        phenotype,
        inputs.n2048_candidate_asset().unwrap().clone(),
        actor.clone(),
    )
    .unwrap();
    let value = CpuValueHead::from_checkpoint(critic.clone()).unwrap();
    let planned = CpuCollectorAssignmentV1 {
        collector_run_id: "synthetic-collect-only".into(),
        backend: FoundationTrainingBackendV1::NativeCpu,
        producer_revision: "v1".into(),
        world_seed: seed,
        sampling_seed: (seed as u32) ^ ((seed >> 32) as u32),
        sampling_counter_start: 0,
        sampling_counter_end: ckpt.sampling_counter,
        lesson: "native-default-fixture".into(),
        episode_config_sha256: [1; 32],
    };
    let cfg = collection.config();
    let version = collection.policy_version();
    collection.seal(planned.clone()).unwrap();
    let shard = read_cpu_collector_output(&output).unwrap();
    let admitted = admit_cpu_collector_shards(
        &trainer,
        &value,
        &inputs,
        cfg,
        version,
        std::slice::from_ref(&planned),
        vec![shard],
        3,
        2,
    )
    .unwrap();
    assert!(!admitted.windows().is_empty());
    assert_eq!(trainer.checkpoint(), actor);
    assert_eq!(value.checkpoint(), critic);
    // Collection output must never be promoted directly as a continuation source.
    assert!(run_cpu_continuation(
        CpuContinuationConfig {
            previous: Some(output),
            output: root.join("must-not-promote"),
            seed: seed + 1,
            ticks: 5,
            temperature: 0.9,
            fixture: false,
        },
        &mut DefaultCpuEpisode,
    )
    .is_err());
}

#[test]
fn cpu_collector_seals_biology_sleep_low_atp_and_rejects_tampering() {
    // 1. Canonical stepping, exact JSON restore, and sealed-authority tamper rejection.
    let (mut host, trainer, _) = host_fixture(None);
    {
        let mut branch = host.snapshot();
        branch.enable_joint_ingest_direct2295(&trainer, true).unwrap();
        let mut saved = branch.checkpoint(&trainer).unwrap();
        assert_eq!((saved.schema_version, saved.joint_membership2177), (15, Some(14)));
        let bytes = serde_json::to_vec(&saved).unwrap();
        let restored = CpuCanonicalHost::from_checkpoint(serde_json::from_slice(&bytes).unwrap(), &trainer).unwrap();
        assert_eq!(bytes, serde_json::to_vec(&restored.checkpoint(&trainer).unwrap()).unwrap());
        saved.joint_membership2177 = Some(15);
        assert!(CpuCanonicalHost::from_checkpoint(saved, &trainer).is_err());
        branch.enable_candidate_opportunity_coverage2313(&trainer).unwrap();
        let maze = branch
            .fork_with_approach_attention_feedback_for_research(&trainer)
            .unwrap()
            .fork_with_active_approach_opportunity_for_research(&trainer)
            .unwrap()
            .fork_with_maze_program_for_research2346(&trainer)
            .unwrap();
        let mut saved = maze.checkpoint(&trainer).unwrap();
        assert_eq!(saved.schema_version, 19);
        saved.schema_version = 18;
        assert!(CpuCanonicalHost::from_checkpoint(saved, &trainer).is_err());
        assert_eq!(branch.checkpoint(&trainer).unwrap().schema_version, 16);
    }
    for _ in 0..3 {
        let step = host.step(&trainer, 1.0).unwrap();
        assert_eq!(step.tick_after.raw(), step.tick_before.raw() + 1);
        for d in step.decisions {
            d.patch.validate_contract().unwrap();
            let pkt = OutcomeCreditPacket::from_sealed_patch(&d.patch).unwrap();
            assert_eq!(pkt.policy_backend(), PolicyBackend::NeuralClosedLoopCpu);
        }
    }
    let ckpt = host.checkpoint(&trainer).unwrap();
    let restored_ckpt: CpuCanonicalCheckpoint = serde_json::from_slice(&serde_json::to_vec(&ckpt).unwrap()).unwrap();
    let mut restored = CpuCanonicalHost::from_checkpoint(restored_ckpt, &trainer).unwrap();
    let a = host.step(&trainer, 1.0).unwrap();
    let b = restored.step(&trainer, 1.0).unwrap();
    assert_eq!(a.decisions.len(), b.decisions.len());
    assert_eq!(
        serde_json::to_vec(&host.checkpoint(&trainer).unwrap()).unwrap(),
        serde_json::to_vec(&restored.checkpoint(&trainer).unwrap()).unwrap()
    );

    // Tampered world brain digest rejects before preparation and leaves state intact.
    let mut tampered = host.snapshot();
    let mut rec = tampered.world().organism_registry().iter().next().unwrap().clone();
    let mut brain = rec.state_graph().brain.content_digest;
    brain[0] ^= 1;
    rec.seal_cognitive_subsystems(rec.biochemistry().tick, brain, rec.state_graph().memory.content_digest).unwrap();
    tampered.world_mut().replace_organism_record_exact(rec).unwrap();
    let mut prepared = false;
    assert!(tampered
        .step_with_preparation(&trainer, 0.9, |d, _| {
            prepared = true;
            Ok(d)
        })
        .is_err());
    assert!(!prepared);
    assert!(CpuCanonicalHost::from_checkpoint(tampered.checkpoint(&trainer).unwrap(), &trainer).is_err());

    // 2. Recovery sleep consolidates and roundtrips authority.
    // A live resolver may see different coordinates from the immutable scaffold.
    // Preserve duplicate proposals in replay order, including signed Q15 extremes.
    let p = trainer.phenotype();
    let target =
        (1..p.neuron_count()).find(|&to| !p.synapses().iter().any(|s| s.source() == 0 && s.target() == to)).unwrap();
    let batch = BoundedReplayBatch {
        schema_version: 1,
        events: vec![],
        synapse_spans: (0..4)
            .map(|id| ReplaySynapseSpan { local_synapse_id: id, sample_start: id, sample_count: 1, reserved: 0 })
            .collect(),
        eligibility_samples: [0, -7, i16::MIN, 13]
            .into_iter()
            .map(|eligibility_q15| ReplayEligibilitySample { event_index: 0, eligibility_q15 })
            .collect(),
        canonical_digest: [0; 4],
    };
    let proposal =
        CoactivationEvidence { region: 0, source: 0, target, coactivation: 1, eligibility: 7, concept_gap_support: 0 };
    assert_eq!(
        batch.structural_evidence(p, true, |_| Some((0, target))),
        [proposal, CoactivationEvidence { eligibility: 32768, ..proposal }]
    );
    let one = |id: usize| (id == 1).then_some((0, target - 1));
    assert!(batch.structural_evidence(p, false, one).is_empty());
    assert_eq!(batch.structural_evidence(p, true, one), [proposal]);
    let id = host.world().organism_registry().iter().next().unwrap().organism_id();
    host.request_recovery_sleep(id).unwrap();
    let mut saw_sleep = false;
    for _ in 0..16 {
        let s = host.step(&trainer, 1.0).unwrap();
        saw_sleep |= s.sleeping_organisms > 0;
    }
    assert!(saw_sleep);
    CpuCanonicalHost::from_checkpoint(host.checkpoint(&trainer).unwrap(), &trainer).unwrap();

    // 3. Empty ATP forces sleep instead of unaffordable awake dispatch.
    let (mut empty_host, empty_trainer, _) = host_fixture(Some(0.0));
    let s = empty_host.step(&empty_trainer, 1.0).unwrap();
    assert_eq!(s.decisions.len(), 0);
    assert_eq!(s.sleeping_organisms, 1);
}

#[test]
fn cpu_collector_shards_roundtrip_and_reject_corrupt_evidence() {
    let (mut host_a, mut trainer, inputs) = host_fixture(None);
    let mut cfg_b = CanonicalNewGameConfig::phase3(0x7A1123, 1).unwrap();
    cfg_b.brain_class = BrainScaleTier::Standard2048;
    let game_b =
        create_canonical_new_game_with_n2048_candidate(&cfg_b, inputs.n2048_candidate_asset().unwrap()).unwrap();
    let mut host_b = CpuCanonicalHost::new_cohort(game_b, &trainer, 43).unwrap();
    let mut critic = value_head(&trainer).checkpoint();
    critic.parameters[critic.feature_count as usize] = 0.5;
    let mut value = CpuValueHead::from_checkpoint(critic).unwrap();
    let cfg = PpoConfig { temperature: 0.9, epochs: 1, ..Default::default() };
    let snapshot = CpuCollectionSnapshotV1::capture(&trainer, &value, &inputs, cfg, 1).unwrap();
    let collect_shard = |host: &mut CpuCanonicalHost, run: &str, terminal: bool| {
        let mut decisions = Vec::new();
        for _ in 0..4 {
            decisions.extend(host.step(&trainer, cfg.temperature).unwrap().decisions);
        }
        let ckpt = host.checkpoint(&trainer).unwrap();
        let mut rec = host.world().organism_registry().iter().next().unwrap().clone();
        if terminal {
            rec.mark_dead(rec.biochemistry().tick).unwrap();
        }
        CpuCollectorShardV1::seal(
            snapshot.clone(),
            CpuCollectorAssignmentV1 {
                collector_run_id: run.into(),
                backend: FoundationTrainingBackendV1::NativeCpu,
                producer_revision: "v1".into(),
                world_seed: 0x7A1123,
                sampling_seed: ckpt.sampling_seed,
                sampling_counter_start: 0,
                sampling_counter_end: ckpt.sampling_counter,
                lesson: "shard-test".into(),
                episode_config_sha256: [2; 32],
            },
            vec![CpuCollectorTrajectoryV1 { final_record: rec, decisions }],
        )
        .unwrap()
    };
    let roundtrip = |shard: CpuCollectorShardV1| -> CpuCollectorShardV1 {
        serde_json::from_slice(&serde_json::to_vec(&shard).unwrap()).unwrap()
    };
    let r1 = roundtrip(collect_shard(&mut host_a, "run-a", false));
    let r2 = roundtrip(collect_shard(&mut host_b, "run-b", true));
    let assignments = [r1.assignment.clone(), r2.assignment.clone()];
    let admit = |shards| admit_cpu_collector_shards(&trainer, &value, &inputs, cfg, 1, &assignments, shards, 2, 1);

    // Corrupted shard must fail closed without mutating optimizers.
    let mut bad = r2.clone();
    bad.trajectories[0].decisions[0].biological_reward += 1.0;
    let before_actor = trainer.checkpoint();
    let before_value = value.checkpoint();
    assert!(bad.validate_seal().is_err());
    let resealed = CpuCollectorShardV1::seal(bad.snapshot, bad.assignment, bad.trajectories).unwrap();
    assert!(admit(vec![r1.clone(), resealed]).is_err());
    assert_eq!(trainer.checkpoint(), before_actor);
    assert_eq!(value.checkpoint(), before_value);

    // Identical local IDs must not leak bootstrap values between living and terminal trajectories.
    let cohort = admit(vec![r1, r2]).unwrap();
    let windows = cohort.windows();
    assert_eq!(windows.len(), 4);
    assert_eq!(windows[1].actor.sequence.burn_in_ticks, 1);
    let ids = cohort.window_trajectories();
    assert_eq!(ids[0].organism_id, ids[2].organism_id);
    assert_ne!(ids[0].collector_run_id, ids[2].collector_run_id);
    let last = |i: usize| windows[i].actor.batch.transitions().last().unwrap();
    assert_eq!((last(1).boundary, last(1).next_value), (PpoBoundary::Truncated, 0.5));
    assert_eq!((last(3).boundary, last(3).next_value), (PpoBoundary::Terminated, 0.));
    cohort.train(&mut trainer, &mut value, &inputs, cfg, 4).unwrap();
    assert_eq!(trainer.optimizer_step(), 1);
    assert_eq!(value.checkpoint().optimizer_step, 1);
}

#[test]
fn cpu_cooperative_round_two_collectors_and_tamper_rejection() {
    let root = TempDir::new("coop-round");
    let (_, trainer_init, inputs) = host_fixture(None);
    let count = trainer_init.phenotype().synapses().len();
    let mut trainer = CpuFoundationTrainer::new(
        trainer_init.phenotype().clone(),
        inputs.n2048_candidate_asset().unwrap().clone(),
        StageTrainableMask::from_synapse_indices(trainer_init.phenotype(), &(0..count as u32 - 1).collect::<Vec<_>>())
            .unwrap(),
        AdamWConfig::default(),
    )
    .unwrap();
    let mut actor = trainer.checkpoint();
    actor.optimizer_step = 16_684;
    actor.update_ages = (0..count).map(|i| 16_684 - (i % 3) as u32).collect();
    actor.first_moment.fill(0.001);
    actor.second_moment.fill(0.002);
    trainer.restore_checkpoint(actor.clone()).unwrap();
    let n = trainer.phenotype().neuron_count() as usize + 1;
    let mut params = vec![0.001; 3 * n];
    params[n..2 * n].fill(0.002);
    params[2 * n..].fill(0.003);
    let source = FoundationTrainingHandoffV1::new(
        FoundationTrainingBackendV1::NativeCpu,
        7399,
        inputs.clone(),
        actor,
        PpoValueHeadCheckpoint {
            feature_count: trainer.phenotype().neuron_count(),
            optimizer_step: 19_800,
            parameters: params,
            last_updated_policy_version: Some(7399),
        },
    )
    .unwrap();
    let source_path = root.join("source.json");
    fs::write(&source_path, serde_json::to_vec(&source).unwrap()).unwrap();
    let value = CpuValueHead::from_checkpoint(source.value.clone()).unwrap();
    let cfg = PpoConfig { temperature: 0.9, epochs: 1, ..Default::default() };
    let snapshot = CpuCollectionSnapshotV1::capture(&trainer, &value, &inputs, cfg, 7400).unwrap();
    let mut collectors = Vec::new();
    let mut members = Vec::new();
    for (run, seed) in [("a-comp", 42_u32), ("b-int", 43_u32)] {
        let dir = root.join(run);
        fs::create_dir(&dir).unwrap();
        let mut gcfg = CanonicalNewGameConfig::phase3(0x7A1123, 1).unwrap();
        gcfg.brain_class = BrainScaleTier::Standard2048;
        let game =
            create_canonical_new_game_with_n2048_candidate(&gcfg, inputs.n2048_candidate_asset().unwrap()).unwrap();
        let mut host = CpuCanonicalHost::new_cohort(game, &trainer, seed).unwrap();
        let mut decisions = Vec::new();
        for _ in 0..4 {
            decisions.extend(host.step(&trainer, cfg.temperature).unwrap().decisions);
        }
        let ckpt = host.checkpoint(&trainer).unwrap();
        let rec = host.world().organism_registry().iter().next().unwrap().clone();
        let shard = CpuCollectorShardV1::seal(
            snapshot.clone(),
            CpuCollectorAssignmentV1 {
                collector_run_id: run.into(),
                backend: FoundationTrainingBackendV1::NativeCpu,
                producer_revision: "v1".into(),
                world_seed: 0x7A1123,
                sampling_seed: seed,
                sampling_counter_start: 0,
                sampling_counter_end: ckpt.sampling_counter,
                lesson: format!("syn-{run}"),
                episode_config_sha256: [1; 32],
            },
            vec![CpuCollectorTrajectoryV1 { final_record: rec, decisions }],
        )
        .unwrap();
        fs::write(
            dir.join("collection-policy.alife-foundation"),
            inputs.n2048_candidate_asset().unwrap().encode_canonical().unwrap(),
        )
        .unwrap();
        fs::write(dir.join("collection-compiler-inputs.json"), serde_json::to_vec(&inputs).unwrap()).unwrap();
        fs::write(dir.join("collection-actor-checkpoint.json"), serde_json::to_vec(&source.actor).unwrap()).unwrap();
        fs::write(dir.join("initial-value-checkpoint.json"), serde_json::to_vec(&source.value).unwrap()).unwrap();
        fs::write(dir.join("collector-checkpoint.json"), serde_json::to_vec(&ckpt).unwrap()).unwrap();
        write_cpu_collector_output(&dir, &shard).unwrap();
        members.push(CpuCooperativeRoundMemberV1 {
            assignment: shard.assignment,
            collector_commit_sha256: Sha256::digest(fs::read(dir.join(CPU_COLLECTOR_COMMIT_FILE)).unwrap()).into(),
        });
        collectors.push(CpuCooperativeRoundInput { collector_run_id: run.into(), directory: dir });
    }
    let plan = CpuCooperativeRoundPlanV1::seal(
        "two-collector-proof".into(),
        Sha256::digest(fs::read(&source_path).unwrap()).into(),
        snapshot,
        cfg,
        2,
        1,
        4,
        members,
    )
    .unwrap();
    let out = root.join("central");
    let result = run_cpu_cooperative_round(&source_path, &plan, &collectors, &out).unwrap();
    assert_eq!(result.output_handoff.policy_version, 7400);
    assert_eq!(result.output_handoff.actor.optimizer_step, 16_685);
    assert_eq!(result.output_handoff.value.optimizer_step, 19_801);
    let frozen = source.actor.weights.len() - 1;
    assert_eq!(result.output_handoff.actor.weights[frozen], source.actor.weights[frozen]);
    assert_eq!(result.output_handoff.actor.update_ages[frozen], source.actor.update_ages[frozen]);
    // Idempotent retry returns the completed round.
    let retried = run_cpu_cooperative_round(&source_path, &plan, &collectors, &out).unwrap();
    assert_eq!(retried.payload_sha256, result.payload_sha256);

    // Resealed age-reset tamper must still be rejected semantically.
    let mut bad = result;
    bad.output_handoff.actor.update_ages[0] = source.actor.update_ages[0];
    let mut h = Sha256::new();
    h.update(b"ALIFE-CPU-COOPERATIVE-ROUND-RESULT-V1");
    serde_json::to_writer(
        &mut h,
        &(
            bad.schema_version,
            &bad.mode,
            &bad.plan,
            &bad.source_handoff,
            &bad.output_handoff,
            &bad.update,
            bad.windows,
            bad.training_rows,
            &bad.window_trajectories,
        ),
    )
    .unwrap();
    bad.payload_sha256 = h.finalize().into();
    fs::write(out.join(CPU_COOPERATIVE_ROUND_RESULT_FILE), serde_json::to_vec(&bad).unwrap()).unwrap();
    assert!(read_cpu_cooperative_round(&out).is_err());
}

#[cfg(feature = "gpu-tests")]
#[test]
fn cpu_gpu_differential_replay_and_gradients_match() {
    for allocation in
        [Default::default(), alife_core::NeuralAllocationV1 { recurrent_edges: -192, ..Default::default() }]
    {
        let (p, s) = n2048_fixture_with_allocation(allocation);
        let cpu = full_trainer(&p, &s);
        let mask = StageTrainableMask::all(&p).unwrap();
        let mut gpu = FoundationTrainer::new_required(p.clone(), s, mask, AdamWConfig::default()).unwrap();
        let q = sample_sequence(&p, 3, 1);
        let adj = vec![vec![0.3, -0.2, 0.1], vec![-0.1, 0.25, 0.05]];
        let ce = cpu.evaluate_replay(&q).unwrap();
        let ge = gpu.evaluate_replay(&q).unwrap();
        for (cr, gr) in ce.candidate_logits.iter().zip(&ge.candidate_logits) {
            for (&a, &b) in cr.iter().zip(gr) {
                near(a, b, 2e-5, 2e-4);
            }
        }
        let cg = cpu.probe_replay_gradients(&q, &adj).unwrap();
        let gg = gpu.probe_replay_gradients(&q, &adj).unwrap();
        near(cg.objective as f32, gg.objective as f32, 1e-4, 1e-3);
        let max_g = cg.gradients.iter().zip(&gg.gradients).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_g < 1e-3, "CPU/GPU gradient max diff {max_g}");
        let expression = alife_core::phenotype::RecurrentExpression::for_brain(&p);
        let retired: Vec<_> = (0..p.synapses().len()).filter(|&id| expression.withdrawn(id)).collect();
        assert_eq!(retired.len(), usize::from(allocation.recurrent_edges.unsigned_abs()));
        for id in retired {
            assert_eq!((cg.gradients[id], gg.gradients[id]), (0., 0.));
        }
    }
}
