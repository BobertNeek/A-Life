use super::*;
use alife_core::*;
use alife_training::*;
use alife_world::persistence::*;

fn sha(v: &impl serde::Serialize) -> String {
    format!("{:x}", Sha256::digest(serde_json::to_vec(v).unwrap()))
}

pub(super) fn game(
    seed: u64,
    id: u64,
    asset: &FoundationWeightAsset,
) -> alife_world::CanonicalNewGame {
    let mut config = alife_world::CanonicalNewGameConfig::phase3(seed, 1).unwrap();
    config.founder_seed_base = 5124;
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = asset.manifest().sensor_profile();
    alife_world::create_canonical_training_new_life(&config, asset, OrganismId(id)).unwrap()
}

// Deliberately metadata-only private closure: exercises typed lineage/identity
// admission without a GPU. The native asset loader must reject this fixture.
// The hardware test below creates the complete actual private asset closure.
pub(super) fn metadata_life(
    game: &alife_world::CanonicalNewGame,
    handoff: &FoundationTrainingHandoffV1,
    stream: u32,
) -> CurrentLifeCheckpointV1 {
    let mut life = CurrentLifeCheckpointV1 {
        world_json: String::new(),
        sleep_journal_json: "{}".into(),
        assets_base64: Default::default(),
    };
    let mut manifest = AssetManifest::empty();
    let mut asset = |name: &str, bytes: Vec<u8>| {
        let digest = PortableAssetDigest::for_bytes(&bytes);
        manifest.entries.push(AssetManifestEntry {
            asset_id: name.into(),
            kind: AssetKind::Other,
            relative_path: format!("{name}.json"),
            digest: digest.clone(),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(bytes.len() as u64),
            provenance: Some("disposable metadata unit fixture; not hardware state".into()),
        });
        life.insert_asset(format!("{name}.json"), &bytes);
        GpuBrainAssetRef {
            asset_id: name.into(),
            digest,
        }
    };
    let p = handoff.clone().admit().unwrap().phenotype;
    let phenotype = asset("phenotype", serde_json::to_vec(&p).unwrap());
    let inputs = asset(
        "inputs",
        serde_json::to_vec(&handoff.compiler_inputs).unwrap(),
    );
    let sampler = alife_gpu_backend::GpuTrainingSamplingConfig {
        seed: stream,
        counter: 0,
        temperature: 0.9,
        demonstrator: None,
    };
    let exact = asset(
        "exact",
        serde_json::to_vec(
            &serde_json::json!({"private_training_sampling":serde_json::to_vec(&sampler).unwrap()}),
        )
        .unwrap(),
    );
    let placeholder = asset("placeholder", b"{}".to_vec());
    let id = game.creatures[0].organism_id;
    let profile = SensorProfileIdentity {
        profile_id: p.sensor_profile().into(),
        profile_schema_version: 1,
        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
    };
    let memory = MemorySidecarState::new_profiled(
        id,
        profile,
        MemoryBankConfig::new(256, 64, 4, 0.72, Confidence::new(0.).unwrap()).unwrap(),
    )
    .unwrap();
    let topology =
        TopologySidecar::new_profiled(id, profile, TopologicalMapConfig::default()).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../alife_world/tests/fixtures/p34/tiny_save.json"
    ))
    .unwrap();
    let policy = BrainActivityPolicyV1::production_v1();
    let brain = GpuBrainSaveState {
        schema_version: GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION,
        organism_id: id,
        phenotype_hash: p.phenotype_hash(),
        capacity_class_id: p.brain_class_id(),
        sensor_profile: profile,
        immutable_phenotype: phenotype,
        phenotype_compiler_inputs: inputs,
        live_structural_topology: None,
        legacy_nano512_compatibility_receipt: None,
        active_weight_generation: 1,
        active_weight_bank: 0,
        active_eligibility_bank: 0,
        learning_transaction_generation: 1,
        lifetime_weights: placeholder.clone(),
        fast_weights: placeholder.clone(),
        eligibility: placeholder.clone(),
        replay_journal: placeholder.clone(),
        replay_journal_generation: 1,
        replay_journal_cursor: 0,
        replay_journal_event_count: 0,
        activation_state: placeholder.clone(),
        neuron_homeostasis: placeholder.clone(),
        checkpoint_tick: Tick::ZERO,
        exact_cognitive_state: Some(exact),
        last_learning_replay_key: None,
        pending_eligibility: None,
        pending_experience_transaction: None,
        memory: MemorySidecarSaveState::from_sidecar(&memory, placeholder.clone(), None, None)
            .unwrap(),
        topology: TopologySidecarSaveSummary::from_sidecar(&topology, placeholder.clone()).unwrap(),
        tracked_objects: alife_world::TrackedObjectRegistry::new(game.world.seed(), 1024)
            .unwrap()
            .save_state(id)
            .unwrap(),
        language_grounding: Default::default(),
        life_statistics: None,
        sleep: SleepState::awake_at(Tick::ZERO),
        sleep_assets: GpuSleepAssetState::default(),
        backend_provenance: serde_json::from_value(
            fixture["creatures"][0]["gpu_brain"]["backend_provenance"].clone(),
        )
        .unwrap(),
        runtime_profile_id: 1,
        runtime_profile_digest: [31, 32, 33, 34],
        activity_policy_version: policy.policy_version,
        activity_policy_digest: policy.policy_digest,
        throttle_replay: ThrottleReplaySaveState::bootstrap(placeholder).unwrap(),
    };
    brain.validate().unwrap();
    let mut save = PortableSaveFile::from_headless_world(
        "new-life-unit-metadata",
        &game.world,
        alife_world::RuntimeConfig::deterministic_default(
            game.world.seed(),
            BrainScaleTier::Standard2048,
        ),
        manifest,
        game.creatures.clone(),
    )
    .unwrap();
    save.creatures[0].gpu_brain = Some(brain);
    life.world_json = serde_json::to_string(&save).unwrap();
    life
}

pub(super) fn terminal() -> CurrentTrainingCheckpointV1 {
    let asset =
        FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let first_game = game(5124, 1, &asset);
    let record = first_game.world.organism_registry().iter().next().unwrap();
    let capacity = BrainCapacityClass::n2048();
    let genome = &record.phenotype().brain_genome;
    let development = alife_runtime::canonical_preparation::foundation_construction_development(
        genome,
        &capacity,
        &record.phenotype().development_state_at(Tick::ZERO).unwrap(),
    )
    .unwrap();
    let base = PhenotypeCompiler::compile(
        genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let asset = FoundationWeightAsset::from_trained_weights(
        &base,
        base.synapses().iter().map(|s| s.genetic_weight()).collect(),
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let mut game = game(5124, 1, &asset);
    let (_, base_inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(
        genome.clone(),
        development,
        asset.clone(),
    )
    .unwrap();
    let transition =
        N2048LivePolicyTransition::adopt_existing_policy(&base_inputs, 11891, asset.clone())
            .unwrap();
    let p = transition.next_phenotype();
    let n = p.synapses().len();
    let mut actor = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: p.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: 25664,
        config: AdamWConfig::default(),
        stage_mask: StageTrainableMask::from_synapse_indices(p, &(1..n as u32).collect::<Vec<_>>())
            .unwrap(),
        weights: p.synapses().iter().map(|s| s.genetic_weight()).collect(),
        first_moment: vec![0.01; n],
        second_moment: vec![0.02; n],
        update_ages: vec![25664; n],
    };
    actor.first_moment[0] = -0.;
    actor.second_moment[0] = f32::from_bits(1);
    actor.update_ages[0] = 2;
    actor.update_ages[1] = 25660;
    let width = p.neuron_count() as usize + 1;
    let mut parameters = vec![0.; width * 3];
    parameters[0] = -0.;
    parameters[width] = 0.01;
    parameters[width * 2] = 0.02;
    let value = PpoValueHeadCheckpoint {
        feature_count: p.neuron_count(),
        optimizer_step: 28780,
        parameters,
        last_updated_policy_version: Some(11891),
    };
    let handoff = FoundationTrainingHandoffV1::new_same_individual(
        FoundationTrainingBackendV1::NativeGpu,
        11891,
        transition.next_inputs().clone(),
        actor,
        value,
    )
    .unwrap();
    // A retained preterminal body with depleted physical reserves must never
    // become the new body's physiology.
    let record = game
        .world
        .organism_registry()
        .iter()
        .next()
        .unwrap()
        .clone();
    let mut chemistry = *record.biochemistry();
    chemistry.body.set_energy(0.001).unwrap();
    let depleted = alife_world::WorldOrganismRecord::new(
        record.organism_id(),
        record.world_entity_id(),
        record.genome().clone(),
        record.phenotype().clone(),
        chemistry,
        record.birth_tick(),
    )
    .unwrap();
    game.world.replace_organism_record_exact(depleted).unwrap();
    let life = metadata_life(&game, &handoff, 77);
    let tag = SameIndividualCurrentV1 {
        schema: 1,
        kind: "same-individual-ppo-v1".into(),
        counting_scope: "retained-same-individual-ppo-since-first-tag".into(),
        progress: SameIndividualProgressV1 {
            session_nonce: 6000,
            organism_id: 1,
            session_start_world_tick: 0,
            world_tick: 0,
            trained_rows: 0,
            completed_updates: 0,
            sampling_temperature: 0.9,
        },
        baseline_current_sha256: "ab".repeat(32),
        baseline_policy_version: 11891,
        baseline_actor_optimizer_step: 25664,
        baseline_value_optimizer_step: 28780,
        baseline_trained_rows: 0,
        baseline_completed_updates: 0,
        total_trained_rows: 0,
        total_completed_updates: 0,
        compiler_inputs_sha256: sha(&handoff.compiler_inputs),
        actor_sha256: sha(&handoff.actor),
        value_sha256: sha(&handoff.value),
        private_life_sha256: sha(&life),
        adopted_foundation_digest: Some(asset.digest()),
        sampling_state: alife_gpu_backend::GpuTrainingSamplingConfig {
            seed: 77,
            counter: 0,
            temperature: 0.9,
            demonstrator: None,
        },
    };
    let source = CurrentTrainingCheckpointV1 {
        schema_version: 1,
        seed: 5124,
        founder_seed_base: 5124,
        seeds: CheckpointSeedsV1 {
            historical_freshness: "unknown".into(),
            excluded_ranges: vec![[5124, 5124], [6000, 6000], [8000, 8010]],
            pending_range: Some([8000, 8010]),
        },
        handoff,
        life: Some(life),
        same_individual: Some(tag),
        terminal_disposition: None,
        training_attempt_origin: None,
        new_life_origin: None,
    };
    source.with_terminal_disposition(&"a1".repeat(32),&"b2".repeat(32),6000,serde_json::json!({"kind":"continuous-terminal-v1","terminal":true,"session_nonce":6000,"source_world_seed":5124,"organism_id":1,"world_tick":4,"terminal_death_tick":4})).unwrap()
}

#[test]
fn new_life_carries_every_head_bit_and_preserves_death_and_reservations() {
    let source = terminal();
    let original = source.encode().unwrap();
    let (game, _) = prepare(&source, 8000, 2).unwrap();
    let next = source
        .seal_new_life(
            &original,
            8000,
            2,
            metadata_life(&game, &source.handoff, 88),
        )
        .unwrap();
    assert_eq!(
        serde_json::to_vec(&source.handoff).unwrap(),
        serde_json::to_vec(&next.handoff).unwrap()
    );
    assert_eq!(next.handoff.actor.optimizer_step, 25664);
    assert_eq!(next.handoff.value.optimizer_step, 28780);
    assert_eq!(next.seeds.pending_range, Some([8002, 8010]));
    assert_eq!(next.seeds.excluded_ranges, source.seeds.excluded_ranges);
    assert_eq!(next.seeds.historical_freshness, "unknown");
    assert_eq!(source.encode().unwrap(), original);
    assert!(source.require_living_continuation().is_err());
    assert!(next.require_living_continuation().is_ok());
    assert_eq!(
        next.new_life_origin.as_ref().unwrap().lives[0].source_terminal,
        source.terminal_disposition.clone().unwrap()
    );
    assert_eq!(
        next.same_individual
            .as_ref()
            .unwrap()
            .total_completed_updates,
        0
    );
    let restored = CurrentTrainingCheckpointV1::decode(&next.encode().unwrap()).unwrap();
    assert_eq!(restored.encode().unwrap(), next.encode().unwrap());
    let old = PortableSaveFile::from_json_str(&source.life.as_ref().unwrap().world_json)
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert!(
        old.organism_registry()
            .iter()
            .next()
            .unwrap()
            .biochemistry()
            .body
            .energy
            < 0.01
    );
    assert!(
        game.world
            .organism_registry()
            .iter()
            .next()
            .unwrap()
            .biochemistry()
            .body
            .energy
            > 0.5
    );
    assert_eq!(game.world.tick(), Tick::ZERO);
    assert_eq!(
        game.world
            .organism_registry()
            .iter()
            .next()
            .unwrap()
            .organism_id(),
        OrganismId(2)
    );
    assert!(
        admit_current_training_checkpoint(next).is_err(),
        "metadata placeholders must never be admitted as native private assets"
    );
}
