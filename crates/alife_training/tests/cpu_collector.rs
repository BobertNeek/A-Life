#![cfg(feature = "cpu-backend")]
use alife_core::*;
use alife_runtime::canonical_preparation::foundation_construction_development;
use alife_training::{cpu::*, AdamWConfig, StageTrainableMask};
use alife_world::*;
#[path = "cpu_collector/collector_shards.rs"]
mod collector_shards;
#[path = "cpu_collector/sealed_authority.rs"]
mod sealed_authority;
fn fixture() -> (CpuCanonicalHost, CpuFoundationTrainer) {
    fixture_atp(None)
}
fn fixture_atp(atp: Option<f32>) -> (CpuCanonicalHost, CpuFoundationTrainer) {
    let (game, trainer) = new_game_fixture(atp);
    (
        CpuCanonicalHost::new_cohort(game, &trainer, 42).unwrap(),
        trainer,
    )
}
fn new_game_fixture(atp: Option<f32>) -> (CanonicalNewGame, CpuFoundationTrainer) {
    let (game, trainer, _) = new_game_with_inputs_fixture(atp);
    (game, trainer)
}
fn new_game_with_inputs_fixture(
    atp: Option<f32>,
) -> (
    CanonicalNewGame,
    CpuFoundationTrainer,
    PhenotypeCompilerInputs,
) {
    new_game_with_profile_fixture(atp, SensorProfile::GroundedObjectSlotsV1)
}
fn new_game_with_profile_fixture(
    atp: Option<f32>,
    profile: SensorProfile,
) -> (
    CanonicalNewGame,
    CpuFoundationTrainer,
    PhenotypeCompilerInputs,
) {
    let builtin = if profile == SensorProfile::GroundedTerrainVisionV1 {
        let capacity = BrainCapacityClass::n2048();
        let genome = BrainGenome::scaffold(0x7A1123, capacity.id());
        let development =
            DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let phenotype = PhenotypeCompiler::compile_testing_procedural_baseline(
            &genome,
            &capacity,
            &development,
            profile,
        )
        .unwrap();
        FoundationWeightAsset::from_phenotype_for_genetic_birth(&phenotype).unwrap()
    } else {
        FoundationWeightAsset::builtin_n2048_v1(profile).unwrap()
    };
    let mut config = CanonicalNewGameConfig::phase3(0x7A1123, 1).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = profile;
    let game = create_canonical_new_game_with_n2048_candidate(&config, &builtin).unwrap();
    let record = game.world.organism_registry().iter().next().unwrap();
    let genome = &record.phenotype().brain_genome;
    let capacity = BrainCapacityClass::n2048();
    let development = foundation_construction_development(
        genome,
        &capacity,
        &record.phenotype().development_state_at(Tick::ZERO).unwrap(),
    )
    .unwrap();
    let base =
        PhenotypeCompiler::compile(genome, &capacity, &development, config.sensor_profile).unwrap();
    let asset = FoundationWeightAsset::from_trained_weights(
        &base,
        base.synapses().iter().map(|s| s.genetic_weight()).collect(),
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let (p, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(
        genome.clone(),
        development,
        asset.clone(),
    )
    .unwrap();
    let mut game = create_canonical_new_game_with_n2048_candidate(&config, &asset).unwrap();
    if let Some(atp) = atp {
        let record = game.world.organism_registry().iter().next().unwrap();
        let mut chemistry = *record.biochemistry();
        chemistry.homeostasis.drives.brain_atp = atp;
        let replacement = WorldOrganismRecord::new(
            record.organism_id(),
            record.world_entity_id(),
            record.genome().clone(),
            record.phenotype().clone(),
            chemistry,
            record.birth_tick(),
        )
        .unwrap();
        game.world
            .replace_organism_record_exact(replacement)
            .unwrap();
    }
    let mask = StageTrainableMask::from_synapse_indices(
        &p,
        &(0..p.synapses().len() as u32).collect::<Vec<_>>(),
    )
    .unwrap();
    let trainer = CpuFoundationTrainer::new(p, asset, mask, AdamWConfig::default()).unwrap();
    (game, trainer, inputs)
}
#[test]
fn canonical_cpu_seals_biology_memory_and_exact_restore_without_an_icd() {
    let (mut host, trainer) = fixture();
    let started = std::time::Instant::now();
    let mut decisions = 0;
    for _ in 0..5 {
        let step = host.step(&trainer, 1.).unwrap();
        assert_eq!(step.tick_after.raw(), step.tick_before.raw() + 1);
        for decision in step.decisions {
            decision.patch.validate_contract().unwrap();
            let packet = OutcomeCreditPacket::from_sealed_patch(&decision.patch).unwrap();
            assert_eq!(packet.policy_backend(), PolicyBackend::NeuralClosedLoopCpu);
            assert!(alife_gpu_backend::GpuOutcomeCreditRecord::try_from(&packet).is_err());
            assert_eq!(
                decision.patch.pre_action().evidence_kind(),
                EvidenceKind::NeuralClosedLoopCpu
            );
            assert_eq!(
                decision.patch.decision().evidence_kind(),
                EvidenceKind::NeuralClosedLoopCpu
            );
            assert!(decision.patch.outcome().measured_physiology.is_some());
            assert_eq!(
                decision.patch.outcome().outcome_tick.raw(),
                decision.patch.pre_action().tick.raw() + 1
            );
            decisions += 1;
        }
    }
    assert!(decisions > 0);
    let checkpoint = host.checkpoint(&trainer).unwrap();
    let json = serde_json::to_vec(&checkpoint).unwrap();
    let checkpoint = serde_json::from_slice(&json).unwrap();
    let mut restored = CpuCanonicalHost::from_checkpoint(checkpoint, &trainer).unwrap();
    let a = host.step(&trainer, 1.).unwrap();
    let b = restored.step(&trainer, 1.).unwrap();
    assert_eq!(a.decisions.len(), b.decisions.len());
    for (a, b) in a.decisions.iter().zip(&b.decisions) {
        assert_eq!(a.patch, b.patch);
        assert_eq!(a.action, b.action);
    }
    assert_eq!(
        serde_json::to_vec(&host.checkpoint(&trainer).unwrap()).unwrap(),
        serde_json::to_vec(&restored.checkpoint(&trainer).unwrap()).unwrap()
    );
    eprintln!(
        "native CPU canonical fixture: valid_decisions={decisions}, wall_seconds={:.6}",
        started.elapsed().as_secs_f64()
    );
}
#[test]
fn canonical_rollout_trains_full_residual_with_native_optimizer_ages() {
    let (mut host, mut trainer) = fixture();
    let mut rows = Vec::new();
    for _ in 0..7 {
        rows.extend(host.step(&trainer, 0.9).unwrap().decisions);
    }
    let phenotype = host
        .world()
        .organism_registry()
        .iter()
        .next()
        .unwrap()
        .phenotype()
        .clone();
    let mut actor = trainer.checkpoint();
    actor.optimizer_step = 16_684;
    actor.update_ages.fill(16_684);
    trainer.restore_checkpoint(actor).unwrap();
    let mut value = CpuValueHead::from_checkpoint(alife_training::PpoValueHeadCheckpoint {
        feature_count: trainer.phenotype().neuron_count(),
        optimizer_step: 19_800,
        parameters: vec![0.; (trainer.phenotype().neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(7399),
    })
    .unwrap();
    let config = alife_training::PpoConfig {
        temperature: 0.9,
        epochs: 1,
        ..Default::default()
    };
    let windows = cpu_training_windows(
        &rows, None, &trainer, &value, &phenotype, 7400, config, 3, 2,
    )
    .unwrap();
    assert_eq!(windows.len(), 2);
    assert_eq!(windows[1].actor.sequence.burn_in_ticks, 2);
    let before = trainer.checkpoint();
    let started = std::time::Instant::now();
    let receipt = train_cpu_residual_cohort(
        &mut trainer,
        &mut value,
        windows.len(),
        windows.len(),
        |i| Ok(windows[i].clone()),
        config,
        7400,
    )
    .unwrap();
    assert_eq!(receipt.actor_optimizer_step, 16_685);
    assert_eq!(receipt.value_optimizer_step, 19_801);
    let trained = trainer.checkpoint();
    assert!(trainer
        .phenotype()
        .synapses()
        .iter()
        .enumerate()
        .any(|(i, s)| matches!(s.kind(), CompiledSynapseKind::Recurrent)
            && trained.first_moment[i] != before.first_moment[i]));
    assert!(trainer
        .weights()
        .iter()
        .zip(before.weights)
        .any(|(a, b)| *a != b));
    let checkpoint = value.checkpoint();
    let json = serde_json::to_vec(&checkpoint).unwrap();
    assert_eq!(
        CpuValueHead::from_checkpoint(serde_json::from_slice(&json).unwrap())
            .unwrap()
            .checkpoint(),
        checkpoint
    );
    assert!(host.step(&trainer, 0.9).is_err());
    eprintln!("native CPU canonical PPO/residual: valid_decisions={}, train_rows={}, actor_age={}, critic_age={}, update_wall_seconds={:.6}",rows.len(),rows.len()-1,receipt.actor_optimizer_step,receipt.value_optimizer_step,started.elapsed().as_secs_f64());
}
#[test]
fn recovery_sleep_replays_structural_state_and_roundtrips_authority() {
    let (mut host, trainer) = fixture();
    for _ in 0..3 {
        host.step(&trainer, 1.).unwrap();
    }
    let id = host
        .world()
        .organism_registry()
        .iter()
        .next()
        .unwrap()
        .organism_id();
    let before = host.checkpoint(&trainer).unwrap();
    assert!(before.residents[0]
        .neural
        .eligibility
        .iter()
        .any(|v| *v != 0.));
    host.request_recovery_sleep(id).unwrap();
    let mut committed = false;
    for _ in 0..14 {
        let step = host.step(&trainer, 1.).unwrap();
        if step.sleep_consolidations > 0 {
            committed = true;
            let checkpoint = host.checkpoint(&trainer).unwrap();
            assert!(checkpoint.residents[0]
                .neural
                .eligibility
                .iter()
                .all(|v| *v == 0.));
            assert!(
                checkpoint.residents[0]
                    .neural_topology
                    .structural
                    .connection_count()
                    > 0
            );
            assert!(
                host.world()
                    .organism_registry()
                    .get(id)
                    .unwrap()
                    .sleep_work_units()
                    > 0
            );
            let mut restored = CpuCanonicalHost::from_checkpoint(
                serde_json::from_slice(&serde_json::to_vec(&checkpoint).unwrap()).unwrap(),
                &trainer,
            )
            .unwrap();
            let a = host.step(&trainer, 1.).unwrap();
            let b = restored.step(&trainer, 1.).unwrap();
            assert_eq!(a.decisions.len(), b.decisions.len());
            assert_eq!(
                serde_json::to_vec(&host.checkpoint(&trainer).unwrap()).unwrap(),
                serde_json::to_vec(&restored.checkpoint(&trainer).unwrap()).unwrap()
            );
            break;
        }
    }
    assert!(committed);
}
#[test]
fn restore_rejects_cross_owner_or_modified_private_state() {
    let (mut host, trainer) = fixture();
    host.step(&trainer, 1.).unwrap();
    let good = host.checkpoint(&trainer).unwrap();
    let mut wrong = good.clone();
    wrong.sampling_counter += 1;
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good.clone();
    wrong.sampling_seed ^= 1;
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good.clone();
    wrong.residents[0].language_grounding = LanguageGroundingLedger::default();
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good.clone();
    wrong.residents[0].neural.fast[0] += 0.1;
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good.clone();
    let topology = &good.residents[0].topology;
    wrong.residents[0].topology = TopologySidecar::new_profiled(
        OrganismId(topology.organism_id_raw),
        topology.profile,
        TopologicalMapConfig::default(),
    )
    .unwrap()
    .export_portable()
    .unwrap();
    TopologySidecar::restore_portable(wrong.residents[0].topology.clone()).unwrap();
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good.clone();
    wrong.residents[0].memory.max_match_count = 3;
    wrong.residents[0].memory.canonical_digest = wrong.residents[0]
        .memory
        .recompute_canonical_digest()
        .unwrap();
    MemorySidecarState::restore_portable(
        wrong.residents[0].memory.profile,
        wrong.residents[0].memory_compaction,
        wrong.residents[0].memory.clone(),
        wrong.residents[0].staged_memory.clone(),
    )
    .unwrap();
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good.clone();
    wrong.residents[0].memory_compaction.next_cycle_id += 1;
    wrong.residents[0]
        .memory_compaction
        .validate_contract()
        .unwrap();
    MemorySidecarState::restore_portable(
        wrong.residents[0].memory.profile,
        wrong.residents[0].memory_compaction,
        wrong.residents[0].memory.clone(),
        wrong.residents[0].staged_memory.clone(),
    )
    .unwrap();
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
    let mut wrong = good;
    wrong.residents[0].neural.organism_id = OrganismId(2);
    assert!(CpuCanonicalHost::from_checkpoint(wrong, &trainer).is_err());
}

#[test]
fn canonical_low_atp_executes_minimum_budget_and_empty_atp_sleeps() {
    let (mut host, trainer) = fixture_atp(Some(0.1));
    let step = host.step(&trainer, 1.).unwrap();
    assert_eq!(step.decisions.len(), 1);
    let decision = &step.decisions[0];
    assert_eq!(decision.replay_tick.microstep_count, 2);
    assert!(decision
        .replay_tick
        .enabled_routes
        .iter()
        .any(|enabled| !enabled));
    assert_eq!(decision.brain_work.microsteps, 2);
    assert_eq!(
        decision.brain_work.neuron_updates,
        2 * u64::from(trainer.phenotype().neuron_count())
    );
    let budget = cpu_activity_budget(
        trainer.phenotype(),
        CpuActivityAnchor {
            organism_id: decision.organism_id,
            tick: Tick::ZERO,
            sequence_cursor: 1,
            previous_dispatch_generation: 0,
            source_frame_digest: [0; 4],
            frame_digest: decision.patch.pre_action().frame_digest().unwrap().0,
        },
        0.1,
        decision.replay_tick.candidates.len() as u32,
        decision.replay_tick.candidates.len() as u32,
    )
    .unwrap();
    assert_eq!(decision.brain_work, budget.work);
    let work = decision.patch.cognitive_work().unwrap();
    assert_eq!(work.synapses_evaluated, decision.brain_work.synapse_ops);
    assert_eq!(
        work.neural_updates,
        2 * u64::from(trainer.phenotype().neuron_count())
    );
    let (mut host, trainer) = fixture_atp(Some(0.));
    let step = host.step(&trainer, 1.).unwrap();
    assert!(step.decisions.is_empty());
    assert_eq!(step.sleeping_organisms, 1);
    CpuCanonicalHost::from_checkpoint(host.checkpoint(&trainer).unwrap(), &trainer).unwrap();
}
