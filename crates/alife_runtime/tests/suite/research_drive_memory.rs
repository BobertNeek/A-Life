use alife_core::topology::ActiveContextLimits;
use alife_core::*;
use alife_runtime::canonical_preparation::{
    attention_selection_policy_for, foundation_construction_development, predictor_for_phenotype,
    prepare_canonical_frame, prepare_canonical_frame_with_drive_memory, CanonicalPreparationInput,
};
use alife_world::{
    create_canonical_new_game_with_n2048_germline_and_breeds, CanonicalNewGameConfig, FoundingBreedPlan,
    HeadlessScenarioBuilder, HeadlessWorld,
};

#[cfg(feature = "gpu-tests")]
fn gpu_backend() -> alife_gpu_backend::GpuClosedLoopBackend {
    alife_gpu_backend::GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile {
        schema_version: 1,
        profile_id: 65_000,
        logical_neural_heap_budget_bytes: 256 << 20,
        physical_allocation_ceiling_bytes: 512 << 20,
        max_hot_brains: 1,
        max_in_flight_batches: 4,
        growth_chunk_slots: 1,
        retain_empty_chunks: 1,
        reserved: [0; 7],
    })
    .unwrap()
}

#[cfg(feature = "gpu-tests")]
fn run_prepared(
    gpu: &mut alife_gpu_backend::GpuClosedLoopBackend,
    brain: &BrainPhenotype,
    input: &CanonicalPreparationInput,
    prepared: &alife_runtime::canonical_preparation::CanonicalPreparedFrame,
) -> (NeuralActionSelection, Vec<u32>) {
    use alife_gpu_backend::{GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput};
    let frame = &prepared.frame;
    let handle = if brain.brain_class_id() == BrainCapacityClass::N4096_RESEARCH_ID {
        gpu.insert_research_brain(frame.organism_id(), brain.clone())
    } else {
        gpu.insert_brain(frame.organism_id(), brain.clone())
    }
    .unwrap();
    let upload = gpu
        .prepare_memory_context_upload(handle, frame, &prepared.memory_recall)
        .unwrap()
        .bind_neural_receptor_effects(input.receptor_effects)
        .unwrap();
    let row = GpuClosedLoopMemoryTickInput::try_new(handle, frame, &upload).unwrap();
    let tick = gpu.tick_memory_batch(&GpuClosedLoopMemoryBatchInput::try_new(vec![row]).unwrap()).unwrap().remove(0);
    let evidence = gpu.candidate_logits_for_evidence(handle, frame, tick.pending_eligibility.identity()).unwrap();
    gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
    gpu.remove_brain(handle).unwrap();
    (tick.selection, evidence.logits.into_iter().map(f32::to_bits).collect())
}

fn world_input(
    world: &mut HeadlessWorld,
    owner: OrganismId,
    brain: &BrainPhenotype,
    body: &CreaturePhenotype,
    chemistry: &BiochemistryState,
) -> (CanonicalPreparationInput, TopologySidecar, MemorySidecarState) {
    let profile = brain.sensor_profile();
    let (draft, candidate_binding) =
        world.perception_frame_draft_with_bindings(owner, world.tick(), profile, chemistry.homeostasis).unwrap();
    let identity = draft.profile_provenance().identity();
    let neural_receptors = chemistry.neural_receptor_frame(body).unwrap();
    let receptor_effects =
        NeuralReceptorEffects::from_frame(&neural_receptors, &NeuralReceptorPhenotype::compile(brain).unwrap())
            .unwrap();
    let input = CanonicalPreparationInput {
        draft,
        candidate_binding,
        sequence_id: ExperienceSequenceId(1),
        homeostasis: chemistry.homeostasis,
        hysteresis: HysteresisState::default(),
        context_limits: ActiveContextLimits::for_brain(brain),
        policy: attention_selection_policy_for(brain),
        lookahead_enabled: false,
        alias_evidence: Default::default(),
        neural_receptors,
        receptor_effects,
    };
    let topology = TopologySidecar::new_profiled(owner, identity, TopologicalMapConfig::default()).unwrap();
    let memory = MemorySidecarState::new_profiled(
        owner,
        identity,
        MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap();
    (input, topology, memory)
}

#[test]
fn canonical_preparation_routes_only_opted_in_research_memory() {
    let profile = SensorProfile::GroundedObjectSlotsV1;
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(177, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let source = PhenotypeCompiler::compile(&genome, &capacity, &development, profile).unwrap();
    let inputs = PhenotypeCompilerInputs::try_new(genome, &capacity, development, profile).unwrap();
    let growth = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
    let research = growth.clone().with_research_drive_memory().unwrap();
    let brain: BrainPhenotype = serde_json::from_slice(&serde_json::to_vec(&research.phenotype).unwrap()).unwrap();
    assert_eq!(brain.phenotype_hash(), research.receipt.target_hash);
    assert!(brain.research_drive_memory_enabled());
    let foundation = FoundationGeneticIdentity::new(177, 1, 1, capacity.id()).unwrap();
    let body = CreatureGenome::early_mammal_founder(177, foundation).unwrap().express().unwrap();
    let owner = OrganismId(7);
    let mut world = HeadlessScenarioBuilder::new(177)
        .agent("observer", owner, Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
        .build()
        .unwrap();
    let chemistry = BiochemistryState::new(&body, world.tick()).unwrap();
    let (input, topology, memory) = world_input(&mut world, owner, &brain, &body, &chemistry);
    let predictor = predictor_for_phenotype(&brain).unwrap();
    let baseline = prepare_canonical_frame(&input, &memory, &topology, &predictor, false).result.unwrap();
    let prepare = |phenotype: &BrainPhenotype| {
        prepare_canonical_frame_with_drive_memory(&input, &memory, &topology, &predictor, false, phenotype, &chemistry)
            .result
    };
    assert!(prepare(&source).is_err());
    assert!(prepare(&growth.phenotype).is_err());
    let enriched = prepare(&brain).unwrap();
    assert_eq!(baseline.frame.base_digest(), enriched.frame.base_digest());
    assert_eq!(baseline.memory_recall.context(), enriched.memory_recall.context());
    assert_eq!(baseline.memory_recall.cognitive_context(), enriched.memory_recall.cognitive_context());
    assert_eq!(baseline.frame.candidates(), enriched.frame.candidates());
    assert!(baseline.frame.context().research_drive_deltas().is_none());
    let rows = enriched.frame.context().research_drive_deltas().unwrap();
    assert_eq!(rows.len(), enriched.frame.candidates().len());
    assert!(rows.iter().flatten().all(|value| value.to_bits() == 0));
    assert_ne!(baseline.frame.frame_digest(), enriched.frame.frame_digest());
    enriched.memory_recall.validate_for_frame(&enriched.frame).unwrap();
    #[cfg(feature = "gpu-tests")]
    {
        let mut gpu = gpu_backend();
        let plain = run_prepared(&mut gpu, &growth.phenotype, &input, &baseline);
        let extended = run_prepared(&mut gpu, &brain, &input, &enriched);
        assert_eq!(plain, extended);
        eprintln!(
            "cold canonical N4096 selection and {} candidate logits identical on {}",
            plain.1.len(),
            gpu.hardware_receipt().adapter_name
        );
    }
}

#[test]
fn certified_r86_keeps_its_ordinary_memory_contract() {
    let bundle = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/standard-n2048-r86");
    let inputs: PhenotypeCompilerInputs =
        serde_json::from_slice(&std::fs::read(bundle.join("compiler-inputs.json")).unwrap()).unwrap();
    let donor: CreatureGenome =
        serde_json::from_slice(&std::fs::read(bundle.join("donor-genome.json")).unwrap()).unwrap();
    let wiring: alife_core::dendritic::InheritedNeuralWiring =
        serde_json::from_slice(&std::fs::read(bundle.join("inherited-wiring.json")).unwrap()).unwrap();
    assert_eq!(wiring.dendritic_branches.branches().len(), 512);
    let mut config = CanonicalNewGameConfig::phase3(177, 4).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = inputs.sensor_profile();
    let mut game = create_canonical_new_game_with_n2048_germline_and_breeds(
        &config,
        &inputs,
        Some(&donor),
        Some(&wiring),
        FoundingBreedPlan::RivalLineages,
        false,
    )
    .unwrap();
    let founder =
        game.world.organism_registry().iter().next().unwrap().authoritative_admission_at(game.world.tick()).unwrap();
    let body = &founder.phenotype;
    let asset = founder.genome.n2048_foundation_candidate.unwrap();
    assert_eq!(asset.weights().len(), 32_768);
    assert_eq!(asset.weights(), inputs.n2048_candidate_asset().unwrap().weights());
    let construction = foundation_construction_development(
        &body.brain_genome,
        &BrainCapacityClass::n2048(),
        &body.development_state_at(founder.age).unwrap(),
    )
    .unwrap();
    let (brain, _) = if asset.is_n2048_experimental_graph() {
        PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
            body.brain_genome.clone(),
            construction,
            asset,
        )
    } else {
        PhenotypeCompiler::compile_n2048_foundation_candidate(body.brain_genome.clone(), construction, asset)
    }
    .unwrap();
    assert_eq!(brain.cognitive_architecture().inherited_wiring(), Some(&wiring));
    assert!(!brain.research_drive_memory_enabled());
    assert!(BrainCapacityClass::production_for_id(BrainCapacityClass::N4096_RESEARCH_ID).is_err());
    let chemistry = founder.biochemistry;
    let (input, topology, memory) = world_input(&mut game.world, founder.organism_id, &brain, body, &chemistry);
    let predictor = predictor_for_phenotype(&brain).unwrap();
    assert!(memory.recall_frame_with_drive_memory(&input.draft, &brain, &chemistry).is_err());
    let prepared = prepare_canonical_frame(&input, &memory, &topology, &predictor, false).result.unwrap();
    assert_eq!(prepared.frame.context().context_kind(), PerceptionContextKind::EpisodicCandidateV1);
    assert_eq!(prepared.frame.context().values().len(), 16 * prepared.frame.candidates().len());
    let layout = alife_gpu_backend::GpuPhenotypeUpload::try_from(&brain).unwrap();
    for row in &layout.decoder_eligibility_metadata {
        if row.decoder_head == DecoderHeadKind::MemoryContext.raw() {
            assert!((24..36).contains(&row.input_lane));
        }
    }
    #[cfg(feature = "gpu-tests")]
    {
        let mut gpu = gpu_backend();
        let actual = run_prepared(&mut gpu, &brain, &input, &prepared);
        eprintln!("R86 {} candidate logits {:?} on {}", actual.1.len(), actual.1, gpu.hardware_receipt().adapter_name);
        #[cfg(feature = "hot-shaders")]
        if let Some(reference) = std::env::var_os("ALIFE_REFERENCE_SHADER_DIR") {
            assert!(gpu.reload_shaders_from_dir_if_changed(std::path::Path::new(&reference)).unwrap());
            assert_eq!(actual, run_prepared(&mut gpu, &brain, &input, &prepared));
            eprintln!("R86 selection and logits match the reference shader bit for bit");
        }
    }
}
