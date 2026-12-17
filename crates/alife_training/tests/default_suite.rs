//! Consolidated default-feature integration tests (handoff, checkpoint & mask validation, GPU tests).
use alife_core::*;
use alife_training::*;

fn n2048_handoff() -> FoundationTrainingHandoffV1 {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0x74_00, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
    let base =
        PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::GroundedObjectSlotsV1).unwrap();
    let asset = FoundationWeightAsset::from_trained_weights(
        &base,
        base.synapses().iter().map(|s| s.genetic_weight()).collect(),
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let (p, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, asset.clone()).unwrap();
    let count = p.synapses().len();
    let actor = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: p.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: 16_684,
        config: AdamWConfig::default(),
        stage_mask: StageTrainableMask::all(&p).unwrap(),
        weights: p.synapses().iter().map(|s| s.genetic_weight()).collect(),
        first_moment: vec![0.01; count],
        second_moment: vec![0.02; count],
        update_ages: vec![16_684; count],
    };
    let value = PpoValueHeadCheckpoint {
        feature_count: p.neuron_count(),
        optimizer_step: 19_800,
        parameters: vec![0.; (p.neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(7400),
    };
    FoundationTrainingHandoffV1::new(FoundationTrainingBackendV1::NativeCpu, 7400, inputs, actor, value).unwrap()
}

#[test]
fn device_free_native_and_same_individual_handoff_preserve_full_adam() {
    let source = n2048_handoff();
    let bytes = serde_json::to_vec(&source).unwrap();
    let restored: FoundationTrainingHandoffV1 = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(source, restored);
    let admitted = restored.admit().unwrap();
    assert_eq!(admitted.actor, source.actor);
    assert_eq!(admitted.value, source.value);
    assert_eq!(admitted.actor.optimizer_step, 16_684);
    assert_eq!(admitted.value.optimizer_step, 19_800);
    admitted.foundation.validate_against(&admitted.phenotype).unwrap();
    assert_eq!(admitted.foundation.weights(), admitted.actor.weights);
    let mut wrong = source.clone();
    wrong.actor.update_ages[0] = 16_685;
    assert!(wrong.validate().is_err());
    wrong.actor.update_ages[0] = source.actor.update_ages[0];
    wrong.value.last_updated_policy_version = Some(7399);
    assert!(wrong.validate().is_err());
    wrong.value.last_updated_policy_version = source.value.last_updated_policy_version;
    wrong.actor.weights[0] += 0.01;
    assert!(wrong.validate().is_err());

    // Same-individual continuation requires explicit live policy provenance and preserves exact Adam.
    let asset = source.compiler_inputs.n2048_candidate_asset().unwrap().clone();
    let inputs = PhenotypeCompilerInputs::try_new_with_live_n2048_policy(
        source.compiler_inputs.genome().clone(),
        &BrainCapacityClass::n2048(),
        source.compiler_inputs.development().clone(),
        source.compiler_inputs.sensor_profile(),
        asset.clone(),
        N2048LivePolicyProvenanceV1 {
            schema: 1,
            birth_foundation_digest: asset.digest(),
            policy_version: source.policy_version,
        },
    )
    .unwrap();
    let phenotype = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
    let mut actor = source.actor.clone();
    actor.phenotype_hash = phenotype.phenotype_hash();
    assert!(FoundationTrainingHandoffV1::new(
        source.origin,
        source.policy_version,
        inputs.clone(),
        actor.clone(),
        source.value.clone(),
    )
    .is_err());
    let same = FoundationTrainingHandoffV1::new_same_individual(
        source.origin,
        source.policy_version,
        inputs,
        actor.clone(),
        source.value.clone(),
    )
    .unwrap();
    assert_eq!(same.continuation, FoundationContinuationKindV1::SameIndividual);
    assert_eq!(serde_json::to_vec(&same.actor).unwrap(), serde_json::to_vec(&actor).unwrap());
    let mut bad = same.clone();
    bad.policy_version += 1;
    assert!(bad.validate().is_err());
    let mut bad = same;
    bad.continuation = FoundationContinuationKindV1::FreshCohort;
    assert!(bad.validate().is_err());
}

#[cfg(feature = "cpu-backend")]
#[test]
fn cpu_updated_founder_exports_handoff_without_age_or_moment_reset() {
    use alife_training::cpu::*;
    let source = n2048_handoff();
    let genome = source.compiler_inputs.genome().clone();
    let development = source.compiler_inputs.development().clone();
    let original = source.actor.weights.clone();
    let components = source.admit().unwrap();
    let mut trainer =
        CpuFoundationTrainer::from_checkpoint(components.phenotype, components.foundation, components.actor).unwrap();
    let mut value = CpuValueHead::from_checkpoint(components.value).unwrap();
    trainer.apply_gradients(&vec![0.01; trainer.weights().len()]).unwrap();
    let n = trainer.phenotype().neuron_count() as usize;
    value
        .residual_step(
            &[vec![0.1; n], vec![0.2; n]],
            &[CriticResidualRow { current: 0, next: 1, reward: 0.2, discount: 0.9 }],
            AdamWConfig::default(),
            0.5,
            7401,
        )
        .unwrap();
    let asset = trainer.export_candidate(TrainingStageManifest::new(1, 1, 1)).unwrap();
    let (p, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, asset.clone()).unwrap();
    trainer.rebind_for_next_cohort(p, asset).unwrap();
    let exported = FoundationTrainingHandoffV1::new(
        FoundationTrainingBackendV1::NativeCpu,
        7401,
        inputs,
        trainer.checkpoint(),
        value.checkpoint(),
    )
    .unwrap();
    let admitted = serde_json::from_slice::<FoundationTrainingHandoffV1>(&serde_json::to_vec(&exported).unwrap())
        .unwrap()
        .admit()
        .unwrap();
    assert_eq!(admitted.actor.optimizer_step, 16_685);
    assert!(admitted.actor.update_ages.iter().all(|a| *a == 16_685));
    assert_eq!(admitted.value.optimizer_step, 19_801);
    assert_eq!(admitted.actor, exported.actor);
    assert_eq!(admitted.value, exported.value);
    assert_ne!(admitted.actor.weights, original);
}

#[test]
fn checkpoint_and_stage_mask_validation_reject_invalid_restore_contracts() {
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0x7A11, capacity.id());
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
    let foundation = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
        &genome,
        &capacity,
        &dev,
        SensorProfile::GroundedObjectSlotsV1,
        &foundation,
    )
    .unwrap();
    foundation.validate_against(&phenotype).unwrap();
    let mask = StageTrainableMask::from_synapse_indices(&phenotype, &[17]).unwrap();
    assert_eq!(mask.len(), phenotype.synapses().len());
    assert_eq!(mask.trainable_count(), 1);
    assert!(mask.is_trainable(17) && !mask.is_trainable(18));

    let n = phenotype.synapses().len();
    assert_eq!(StageTrainableMask::all(&phenotype).unwrap().trainable_count(), n);
    assert!(StageTrainableMask::from_route_indices(&phenotype, &[]).is_err());
    let recurrent = StageTrainableMask::recurrent_only(&phenotype).unwrap();
    for (index, edge) in phenotype.synapses().iter().enumerate() {
        assert_eq!(recurrent.is_trainable(index), matches!(edge.kind(), CompiledSynapseKind::Recurrent));
    }
    let checkpoint = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: phenotype.phenotype_hash(),
        source_foundation_digest: foundation.digest(),
        optimizer_step: 1,
        config: AdamWConfig::default(),
        stage_mask: mask,
        weights: foundation.weights().to_vec(),
        first_moment: vec![0.0; n],
        second_moment: vec![0.0; n],
        update_ages: vec![0; n],
    };
    let reject = |name: &str, c: FoundationTrainerCheckpoint| {
        assert!(c.validate_for(&phenotype, foundation.digest()).is_err(), "{name}");
    };
    type Mutation = (&'static str, fn(&mut FoundationTrainerCheckpoint));
    let mutations: [Mutation; 12] = [
        ("empty first moment", |c| c.first_moment.clear()),
        ("schema", |c| c.schema_version = 1),
        ("phenotype", |c| c.phenotype_hash.0[0] ^= 1),
        ("asset", |c| c.source_foundation_digest = Blake3Digest::default()),
        ("config", |c| c.config.learning_rate = 0.0),
        ("age beyond step", |c| c.update_ages[0] = 2),
        ("first moment without age", |c| c.first_moment[0] = 0.1),
        ("second moment without age", |c| c.second_moment[0] = 0.1),
        ("nonfinite weight", |c| c.weights[0] = f32::NAN),
        ("nonfinite m", |c| c.first_moment[0] = f32::INFINITY),
        ("nonfinite v", |c| c.second_moment[0] = f32::INFINITY),
        ("negative v", |c| {
            c.update_ages[0] = 1;
            c.second_moment[0] = -0.1;
        }),
    ];
    for (name, mutate) in mutations {
        let mut changed = checkpoint.clone();
        mutate(&mut changed);
        reject(name, changed);
    }
    for word in [0, 2] {
        let mut changed = checkpoint.clone();
        changed.stage_mask = serde_json::from_value(serde_json::json!({ "words": vec![word; n] })).unwrap();
        reject("invalid mask words", changed);
    }
    // Value head checkpoint validation without GPU.
    let valid = PpoValueHeadCheckpoint {
        feature_count: 2,
        optimizer_step: 1,
        parameters: vec![0.0; 9],
        last_updated_policy_version: Some(7),
    };
    assert!(PpoTrainingState::from_checkpoint(valid.clone()).is_ok());
    let mut bad = valid.clone();
    bad.parameters.clear();
    assert!(PpoTrainingState::from_checkpoint(bad).is_err());
    let mut bad = valid.clone();
    bad.parameters[0] = f32::NAN;
    assert!(PpoTrainingState::from_checkpoint(bad).is_err());
    let mut bad = valid;
    bad.parameters[6] = -0.1;
    assert!(PpoTrainingState::from_checkpoint(bad).is_err());
}

#[cfg(feature = "gpu-tests")]
mod gpu {
    use super::*;

    #[test]
    fn typed_cpu_handoff_restores_gpu_training_session_without_reset() {
        let source = n2048_handoff();
        let backend = alife_gpu_backend::GpuClosedLoopBackend::new_required(
            alife_gpu_backend::GpuRuntimeProfile::production_v1(),
        )
        .unwrap();
        let session =
            alife_runtime::GpuAuthoritativeSession::new(backend, alife_runtime::GpuSessionConsumerKind::Training);
        let (mut trainer, mut value) = source.clone().into_gpu_training_session(session).unwrap();
        let p = trainer.phenotype();
        let n = p.neuron_count() as usize;
        let sequence = TrainingSequence {
            phenotype_hash: p.phenotype_hash(),
            initial: TrainingInitialState {
                activations: vec![0.; n],
                activity_ema: vec![0.; n],
                metabolic_load: vec![0.; n],
                dendrites: Default::default(),
            },
            ticks: vec![TrainingReplayTick {
                encoded_inputs: vec![0.; n],
                projection_gain: 1.,
                local_threshold_shift: 0.,
                microstep_count: u32::from(p.microstep_count()),
                enabled_routes: vec![true; p.projections().len()],
                effective_weight_offsets: vec![0.; p.synapses().len()],
                structural_synapses: vec![],
                candidates: vec![TrainingReplayCandidate {
                    memory_readout: None,
                    family: CandidateActionFamily::Other,
                    decoder_inputs: [0.; 54],
                    innate_bias: 0.,
                }],
            }],
            burn_in_ticks: 0,
            memory_candidate_gain: p.candidate_decoder().memory_channel().map_or(0., |m| m.max_candidate_gain()),
        };
        trainer.prepare_replay(&sequence).unwrap();
        value.prepare_for_replay(&trainer).unwrap();
        // The frozen critic must differentiate through the next state and the bias,
        // while keeping the restored training session untouched.
        let mut features = [vec![0.; n], vec![0.; n]];
        features[0][0] = 1.;
        features[1][1] = 1.;
        let rows = [CriticResidualRow { current: 0, next: 1, reward: 1., discount: 0.5 }];
        let session = trainer.session();
        let mut critic = FrozenCriticResidualExperiment::new(session, &source.value, &features, &rows, 1).unwrap();
        assert_eq!(critic.evaluate(session).unwrap(), [[0., 0., -1., 0.5]]);
        let mut expected = vec![0.; n + 1];
        expected[0] = -1.;
        expected[1] = 0.5;
        expected[n] = -0.5;
        assert_eq!(critic.gradient_snapshot(session).unwrap(), expected);
        critic.step(session, AdamWConfig::default()).unwrap();
        let calibrated = critic.checkpoint(session).unwrap();
        assert_eq!(calibrated.optimizer_step, source.value.optimizer_step + 1);
        assert_eq!(calibrated.last_updated_policy_version, source.value.last_updated_policy_version);
        assert!(calibrated.parameters[0] > 0. && calibrated.parameters[1] < 0. && calibrated.parameters[n] > 0.);
        assert_eq!(trainer.checkpoint().unwrap(), source.actor);
        assert_eq!(value.checkpoint(trainer.session()).unwrap(), source.value);
    }

    #[test]
    fn n2048_gpu_adamw_and_speech_payload_train_and_export() {
        // Export uses the current trainable ABI. Migrated v1 assets are bound
        // to their source digest and cannot represent a changed policy.
        let handoff = n2048_handoff();
        let genome = handoff.compiler_inputs.genome().clone();
        let development = handoff.compiler_inputs.development().clone();
        let source = handoff.admit().unwrap();
        let phenotype = source.phenotype;
        let n = phenotype.neuron_count() as usize;
        let chosen = phenotype
            .synapses()
            .iter()
            .position(
                |s| matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::SpeechPayload),
            )
            .unwrap() as u32;
        let mask = StageTrainableMask::from_synapse_indices(&phenotype, &[chosen]).unwrap();
        let mut trainer = FoundationTrainer::new_required(
            phenotype.clone(),
            source.foundation,
            mask,
            AdamWConfig { learning_rate: 1.0e-2, ..AdamWConfig::default() },
        )
        .unwrap();
        let mut inputs = vec![0.0; n];
        inputs[phenotype.candidate_decoder().motor_start() as usize + 128] = 0.5;
        let seq = TrainingSequence {
            phenotype_hash: phenotype.phenotype_hash(),
            initial: TrainingInitialState {
                activations: vec![0.1; n],
                activity_ema: vec![0.1; n],
                metabolic_load: vec![0.05; n],
                dendrites: Default::default(),
            },
            ticks: vec![TrainingReplayTick {
                encoded_inputs: inputs,
                projection_gain: 1.0,
                local_threshold_shift: 0.0,
                microstep_count: u32::from(phenotype.microstep_count()),
                enabled_routes: vec![true; phenotype.projections().len()],
                effective_weight_offsets: vec![0.0; phenotype.synapses().len()],
                structural_synapses: Vec::new(),
                candidates: vec![TrainingReplayCandidate {
                    memory_readout: None,
                    family: CandidateActionFamily::Other,
                    decoder_inputs: [0.0; 54],
                    innate_bias: 0.0,
                }],
            }],
            burn_in_ticks: 0,
            memory_candidate_gain: phenotype
                .candidate_decoder()
                .memory_channel()
                .map_or(0.0, |m| m.max_candidate_gain()),
        };
        let speech_targets = vec![Some(ReplaySpeechTarget {
            token: Some(42),
            continuation: [0; 5],
            act: SpeechActKind::Request,
            weight: 1.0,
        })];
        let before = trainer.read_weights().unwrap();
        let mut state = PpoTrainingState::default();
        let ex = ImitationExample {
            candidate_count: 1,
            representative_mask: 1,
            motor_masks: [0; 6],
            forced_slots: vec![Some(4)],
            target: ImitationTarget { representative: Some(1), motors: [None; 6] },
        };
        let diag = train_recurrent_imitation_with_diagnostics(&mut trainer, &mut state, 1, 1, 1, 1.0, 1.0, |_| {
            Ok(ImitationTrainingWindow {
                sequence: seq.clone(),
                examples: vec![ex.clone()],
                speech_targets: speech_targets.clone(),
                episode_weight: 1.0,
            })
        })
        .unwrap();
        assert_eq!(diag.action_losses.len(), 1);
        assert_eq!(trainer.optimizer_step(), 1);
        let after = trainer.read_weights().unwrap();
        assert_ne!(before[chosen as usize], after[chosen as usize]);
        for (i, (&a, &b)) in before.iter().zip(&after).enumerate() {
            if i != chosen as usize {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let exported = trainer.export_candidate(TrainingStageManifest::new(1, 1, 1)).unwrap();
        assert_eq!(exported.weights(), after);
        // The original phenotype remains bound to the pre-update weights.
        assert!(exported.validate_against(&phenotype).is_err());
        let (updated, _) =
            PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, exported.clone()).unwrap();
        exported.validate_against(&updated).unwrap();
    }

    #[test]
    fn n2048_gpu_ppo_and_imitation_objective_update_and_checkpoint() {
        let cap = BrainCapacityClass::n2048();
        let genome = BrainGenome::scaffold(0xBEEF_2048, cap.id());
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
        let foundation = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        let p = PhenotypeCompiler::compile_from_foundation_asset(
            &genome,
            &cap,
            &dev,
            SensorProfile::GroundedObjectSlotsV1,
            &foundation,
        )
        .unwrap();
        let n = p.neuron_count() as usize;
        let dec = p
            .synapses()
            .iter()
            .position(
                |s| matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::ActionCandidate),
            )
            .unwrap() as u32;
        let mask = StageTrainableMask::from_synapse_indices(&p, &[dec]).unwrap();
        let mut trainer = FoundationTrainer::new_required(p.clone(), foundation, mask, AdamWConfig::default()).unwrap();
        let mut state = PpoTrainingState::default();
        let seq = TrainingSequence {
            phenotype_hash: p.phenotype_hash(),
            initial: TrainingInitialState {
                activations: vec![0.1; n],
                activity_ema: vec![0.1; n],
                metabolic_load: vec![0.05; n],
                dendrites: Default::default(),
            },
            ticks: vec![TrainingReplayTick {
                encoded_inputs: vec![0.1; n],
                projection_gain: 1.0,
                local_threshold_shift: 0.0,
                microstep_count: u32::from(p.microstep_count()),
                enabled_routes: vec![true; p.projections().len()],
                effective_weight_offsets: vec![0.0; p.synapses().len()],
                structural_synapses: Vec::new(),
                candidates: vec![
                    TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Approach,
                        decoder_inputs: [0.2; 54],
                        innate_bias: 0.0,
                    },
                    TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Other,
                        decoder_inputs: [0.1; 54],
                        innate_bias: 0.0,
                    },
                ],
            }],
            burn_in_ticks: 0,
            memory_candidate_gain: p.candidate_decoder().memory_channel().map_or(0.0, |m| m.max_candidate_gain()),
        };
        let eval = trainer.evaluate_replay(&seq).unwrap();
        let logits = &eval.candidate_logits[0];
        let m = logits[0].max(logits[1]);
        let logp = (logits[0] - m) - ((logits[0] - m).exp() + (logits[1] - m).exp()).ln();
        let action = PpoJointAction {
            candidate_count: 2,
            representative_mask: 3,
            motor_masks: [0; 6],
            representative: 0,
            forced_slots: vec![Some(0), Some(4)],
            motor_candidates: [Some(0), None, None, None, None, None],
            old_joint_log_probability: logp,
            temperature: 1.0,
        };
        let batch = PpoBatch::from_rollout(
            1,
            vec![PpoTransition {
                policy_version: 1,
                trajectory_id: 1,
                step: 0,
                action,
                reward: 1.0,
                old_value: 0.0,
                next_value: 0.0,
                elapsed_seconds: 1.0,
                boundary: PpoBoundary::Terminated,
            }],
            PpoConfig::default(),
        )
        .unwrap();
        let receipt = train_recurrent_ppo(&mut trainer, &mut state, &seq, &batch, PpoConfig::default(), 1).unwrap();
        assert_eq!(receipt.completed_epochs, 2);
        assert_eq!(trainer.checkpoint().unwrap().optimizer_step, 2);
        assert_eq!(state.checkpoint(trainer.session()).unwrap().optimizer_step, 2);
    }
}
