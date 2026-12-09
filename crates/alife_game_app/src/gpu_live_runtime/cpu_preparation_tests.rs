//! CPU-only contracts for the production runner. No device, provider or neural
//! dispatch is created: device commit atomicity needs the separate GPU suite.
use super::*;
use alife_core::{HysteresisState, StableFocusIdentity};
use alife_world::HeadlessScenarioBuilder;
use std::sync::atomic::{AtomicUsize, Ordering};

struct OwnerFixture {
    input: CapturedCpuPreparation,
    memory: MemorySidecarState,
    topology: TopologySidecar,
    predictor: GroundedSuccessorPredictor,
}

impl OwnerFixture {
    fn new(owner: u64, learned: bool) -> Self {
        Self::profiled(
            owner,
            learned,
            SensorProfile::GroundedObjectSlotsV1,
            BrainScaleTier::Nano512,
        )
    }

    fn profiled(
        owner: u64,
        learned: bool,
        sensor_profile: SensorProfile,
        brain_class: BrainScaleTier,
    ) -> Self {
        let organism = OrganismId(owner);
        // Keep the established object-slot scenario; TerrainVision only sees
        // the forward cone, so both distinct foods must lie ahead of its gaze.
        let food_b = if sensor_profile == SensorProfile::GroundedTerrainVisionV1 {
            Vec3f::new(2.0, 0.0, -1.0)
        } else {
            Vec3f::new(-2.0, 0.0, 0.0)
        };
        let mut world = HeadlessScenarioBuilder::new(77_112)
            .agent("agent", organism, Vec3f::ZERO)
            .food("food-a", Vec3f::new(4.0, 0.0, 0.0), 0.8)
            .food("food-b", food_b, 0.8)
            .build()
            .unwrap();
        if brain_class == BrainScaleTier::Nano512 {
            super::super::tests::register_sealing_test_organism(&mut world, organism);
        } else {
            let (asset, _) = terrain_reference_foundation();
            let manifest = asset.manifest();
            let identity = FoundationGeneticIdentity::new(
                manifest.foundation_id().raw(),
                manifest.foundation_version().raw() as u16,
                manifest.compatibility_family_id().raw(),
                BrainCapacityClass::N2048_ID,
            )
            .unwrap();
            let genome = alife_core::CreatureGenome::early_mammal_founder(9_308, identity).unwrap();
            let phenotype = genome.express().unwrap();
            let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
            let entity = world.organism_entity_ids()[0].1;
            world
                .register_organism_record(
                    WorldOrganismRecord::new(
                        organism,
                        entity,
                        genome,
                        phenotype,
                        biology,
                        Tick::ZERO,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let draft = world
            .perception_frame_draft(
                organism,
                Tick::ZERO,
                sensor_profile,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        assert_eq!(draft.grounded_object_slots().len(), 2);
        let object_b = draft
            .grounded_object_slots()
            .iter()
            .find(|s| {
                if sensor_profile == SensorProfile::GroundedTerrainVisionV1 {
                    s.bearing[0] < 0.0
                } else {
                    s.bearing[1] < 0.0
                }
            })
            .unwrap()
            .tracked_object_id;
        let phenotype = if brain_class == BrainScaleTier::Nano512 {
            GpuLiveBrainRuntime::compile_birth(&world, brain_class, sensor_profile, organism)
                .unwrap()
                .0
        } else {
            terrain_reference_foundation().1
        };
        let canonical = world.organism_registry().get(organism).unwrap();
        let mut neural_receptors = canonical
            .biochemistry()
            .neural_receptor_frame(canonical.phenotype())
            .unwrap();
        // Retimed immutable perception lets earlier sealed episodes be recalled.
        let tick = Tick::new(1_000);
        neural_receptors.source_tick = tick;
        let mut receptor_effects = NeuralReceptorEffects::from_frame(
            &neural_receptors,
            &NeuralReceptorPhenotype::compile(&phenotype).unwrap(),
        )
        .unwrap();
        receptor_effects.regional_excitability = 1.5;
        receptor_effects.attention_gain = 1.5;
        receptor_effects.projection_gain = 1.0;
        receptor_effects.local_threshold_shift = 0.0;
        let homeostasis = HomeostaticSnapshot::baseline(tick);
        let mut sensory = draft.sensory().clone();
        sensory.tick = tick;
        let draft = PerceptionFrameDraft::new(
            organism,
            tick,
            draft.sensor_profile(),
            sensory,
            draft.body(),
            homeostasis,
            draft.candidates().to_vec(),
            alife_core::SensorProfileProvenance::new(
                draft.sensor_profile(),
                SensoryAbiVersion::CURRENT,
                tick,
            )
            .unwrap(),
            draft.grounded_object_slots().to_vec(),
        )
        .unwrap();
        let memory =
            GpuLiveBrainRuntime::new_memory_sidecar(organism, draft.sensor_profile()).unwrap();
        let topology = TopologySidecar::new_profiled(
            organism,
            draft.profile_provenance().identity(),
            TopologicalMapConfig::default(),
        )
        .unwrap();
        let mut predictor =
            GroundedSuccessorPredictor::with_learning_rate(0.1 + (owner % 5) as f32 * 0.01)
                .unwrap();
        let sequence_id = ExperienceSequenceId(1_001 + owner);
        if learned {
            let candidate = &draft.candidates()[0];
            let command = candidate
                .to_command(organism, candidate.sensor_confidence)
                .unwrap();
            let bundle = alife_core::arbitrate_gpu_selected_command_into_factorized_bundle(
                organism,
                sequence_id,
                tick,
                Vec::new(),
                &command,
                None,
                false,
            )
            .unwrap();
            let source = grounded_semantic_state_from_draft(&draft).unwrap();
            let target = SemanticStateVector::new(vec![0.8; source.len()]).unwrap();
            let receipt = PredictionTargetReceipt::for_successor(
                organism,
                sequence_id,
                candidate.action_id,
                tick,
                draft.base_digest().0,
                source,
                JointMotorCondition::from_bundle(&bundle).unwrap(),
                target,
            )
            .unwrap();
            predictor.observe(&receipt).unwrap();
            assert!(predictor.has_acquired_state());
        }
        Self {
            input: CapturedCpuPreparation {
                forecast_enabled: true,
                lookahead_enabled: false,
                alias_evidence: Default::default(),
                candidate_binding: None,
                approximate_cache: None,
                draft,
                sequence_id,
                homeostasis,
                hysteresis: HysteresisState {
                    previous_identity: Some(StableFocusIdentity::TrackedObject(object_b)),
                    retained_ticks: (owner % 7) as u16 + 2,
                    ..HysteresisState::default()
                },
                policy: AttentionSelectionPolicy {
                    focal_capacity: 1,
                    protected_minimum: 1,
                    requested_focal_count: 1,
                    switch_cost: NormalizedScalar(0.01),
                    hysteresis_margin: NormalizedScalar(0.01),
                },
                neural_receptors,
                receptor_effects,
            },
            memory,
            topology,
            predictor,
        }
    }

    fn job<'a>(&'a self, slot: &'a GpuBrainSlot) -> CpuPreparationJob<'a> {
        CpuPreparationJob {
            input: &self.input,
            slot: Some(slot),
            memory: Some(&self.memory),
            topology: Some(&self.topology),
            predictor: Some(&self.predictor),
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        // Memory sidecars intentionally are not Serialize. Their full portable
        // active bank and compaction checkpoint are the durable typed snapshot.
        serde_json::json!({ "input_draft": self.input.draft,
            "receptors": self.input.neural_receptors, "effects": self.input.receptor_effects,
            "hysteresis": self.input.hysteresis, "bank": self.memory.export_active_bank().unwrap(),
            "compaction": self.memory.compaction_checkpoint(), "topology": self.topology,
            "predictor": self.predictor })
    }
}

fn terrain_reference_foundation() -> (FoundationWeightAsset, alife_core::BrainPhenotype) {
    // Same native CPU construction as initial_n2048_care_asset. Builtins reject
    // TerrainVision; do not relabel an object-slot asset or use obsolete metadata.
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(77_112, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar(1.0));
    let native = PhenotypeCompiler::compile_testing_procedural_baseline(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedTerrainVisionV1,
    )
    .unwrap();
    let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
    let (phenotype, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, asset.clone())
            .unwrap();
    assert_eq!(
        PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap(),
        phenotype
    );
    assert_eq!(
        phenotype.sensor_profile(),
        SensorProfile::GroundedTerrainVisionV1
    );
    (asset, phenotype)
}

fn canonical_slots(count: usize) -> Vec<GpuBrainSlot> {
    let asset = FoundationWeightAsset::decode_canonical(include_bytes!(
        "../../../../assets/founders/scaled-choice-nociceptive-v1/candidate.alife-foundation"
    ))
    .unwrap();
    let manifest = asset.manifest();
    let identity = FoundationGeneticIdentity::new(
        manifest.foundation_id().raw(),
        manifest.foundation_version().raw() as u16,
        manifest.compatibility_family_id().raw(),
        manifest.capacity_class_id(),
    )
    .unwrap();
    let extension = alife_core::CognitiveChannelExtensionV1::try_new_v1(
        identity,
        alife_core::ActionCandidateCreditProfileV1::SignedChoiceReadouts,
    )
    .unwrap();
    let candidate =
        alife_core::Nano512ActionCreditCandidateV2::new_with_cognitive_extension(&asset, extension)
            .unwrap();
    let (phenotype, _) =
        PhenotypeCompiler::compile_nano512_action_credit_candidate(&candidate).unwrap();
    let mut bucket =
        alife_gpu_backend::GpuClassBucketPlan::new(BrainCapacityClass::n512(), count as u32)
            .unwrap();
    (0..count)
        .map(|index| {
            let slot = bucket
                .insert_phenotype(index as u32, 1, &phenotype)
                .unwrap();
            assert_eq!(slot.decoder_input_stride(), 54);
            slot
        })
        .collect()
}

fn assert_same_trace(actual: &CpuPreparationOutcome, expected: &CpuPreparationOutcome) {
    // Full PartialEq includes final keys/receipts, routed candidate order,
    // cognitive projection, receptor binding and literal upload words.
    assert_eq!(actual.result, expected.result);
    assert_eq!(actual.stage, expected.stage);
    assert_eq!(actual.hysteresis, expected.hysteresis);
}

fn visits(count: usize) -> PreparationFaults {
    PreparationFaults {
        visits: (0..count).map(|_| AtomicUsize::new(0)).collect(),
        ..Default::default()
    }
}

fn assert_once(faults: &PreparationFaults) {
    assert!(faults.visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
}

#[test]
fn one_owner_early_or_late_failure_does_not_corrupt_other_rows_or_hysteresis() {
    let fixtures: Vec<_> = (0..8)
        .map(|index| OwnerFixture::new(3 + index * 7, true))
        .collect();
    let slots = canonical_slots(fixtures.len());
    let before: Vec<_> = fixtures.iter().map(OwnerFixture::snapshot).collect();
    let good_jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();
    let expected = prepare_cpu_rows(&good_jobs, 1, false).unwrap();
    // Exercise a bad job in each half, both before attention and after attention.
    for failing in [1, 6] {
        for late in [false, true] {
            let mut jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();
            if late {
                jobs[failing].slot = None;
            } else {
                jobs[failing].memory = None;
            }
            let faults = visits(jobs.len());
            let actual = prepare_cpu_rows_inner(&jobs, 2, false, &faults).unwrap();
            let serial = prepare_cpu_rows(&jobs, 1, false).unwrap();
            assert_once(&faults);
            for (index, row) in actual.iter().enumerate() {
                assert_same_trace(row, &serial[index]);
                if index != failing {
                    assert_same_trace(row, &expected[index]);
                }
            }
            let failed = &actual[failing];
            assert_eq!(
                failed.result,
                Err(ScaffoldContractError::BrainOwnershipMismatch)
            );
            assert_eq!(
                failed.stage,
                if late {
                    "GPU memory upload"
                } else {
                    "baseline recall"
                }
            );
            assert_eq!(
                failed.hysteresis,
                if late {
                    expected[failing].hysteresis
                } else {
                    None
                }
            );
        }
    }
    assert_eq!(
        fixtures
            .iter()
            .map(OwnerFixture::snapshot)
            .collect::<Vec<_>>(),
        before
    );
}

#[test]
fn caller_and_child_panics_fail_without_partial_results_and_always_join() {
    let fixtures: Vec<_> = (0..8)
        .map(|index| OwnerFixture::new(1 + index * 9, true))
        .collect();
    let slots = canonical_slots(fixtures.len());
    let jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();
    let before: Vec<_> = fixtures.iter().map(OwnerFixture::snapshot).collect();
    for panic_row in [0, 4] {
        let mut faults = visits(jobs.len());
        faults.panic_row = Some(panic_row);
        let result = prepare_cpu_rows_inner(&jobs, 2, false, &faults);
        assert!(matches!(
            result,
            Err(ScaffoldContractError::InvalidDecisionEvidence)
        ));
        assert_eq!(faults.visits[panic_row].load(Ordering::Relaxed), 1);
        let completed_half = if panic_row == 0 { 4..8 } else { 0..4 };
        for index in completed_half {
            assert_eq!(faults.visits[index].load(Ordering::Relaxed), 1);
        }
        assert!(faults.visits.iter().all(|v| v.load(Ordering::Relaxed) <= 1));
        // Seeing every row in the healthy child when caller panics establishes
        // that the runner joined it before returning its whole-batch error.
        assert_eq!(
            fixtures
                .iter()
                .map(OwnerFixture::snapshot)
                .collect::<Vec<_>>(),
            before
        );
    }
}

#[test]
fn preparation_panics_roll_back_the_real_staged_tick_wrapper() {
    struct TestAuthority {
        world: HeadlessWorld,
        residents: BTreeMap<u64, ResidentCognition>,
    }
    impl LiveAuthorityOwner for TestAuthority {
        fn world_and_residents(
            &mut self,
        ) -> (&mut HeadlessWorld, &mut BTreeMap<u64, ResidentCognition>) {
            (&mut self.world, &mut self.residents)
        }
    }
    let fixtures: Vec<_> = (0..8)
        .map(|index| OwnerFixture::new(1 + index * 3, true))
        .collect();
    let slots = canonical_slots(fixtures.len());
    let jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();
    let mut authority = TestAuthority {
        world: HeadlessScenarioBuilder::new(8)
            .food("food", Vec3f::ZERO, 0.8)
            .build()
            .unwrap(),
        residents: BTreeMap::new(),
    };
    let initial = authority.world.canonical_signature_digest().unwrap();
    for panic_row in [0, 4] {
        let mut faults = visits(jobs.len());
        faults.panic_row = Some(panic_row);
        let continuation_visits = AtomicUsize::new(0);
        let (result, _) = tick_with_sleep_progress_inner(&mut authority, false, |owner| {
            owner.world.try_advance_tick().unwrap();
            assert_ne!(owner.world.canonical_signature_digest().unwrap(), initial);
            let prepared = prepare_cpu_rows_inner(&jobs, 2, false, &faults)?;
            // Explicit test boundary marking where dispatch could continue.
            // This counter is not a simulated GPU commit or learning receipt.
            continuation_visits.fetch_add(1, Ordering::Relaxed);
            Ok::<_, ScaffoldContractError>(prepared.len())
        });
        assert_eq!(result, Err(ScaffoldContractError::InvalidDecisionEvidence));
        assert_eq!(continuation_visits.load(Ordering::Relaxed), 0);
        assert_eq!(authority.world.tick(), Tick::ZERO);
        assert_eq!(
            authority.world.canonical_signature_digest().unwrap(),
            initial
        );
    }
}

#[test]
fn preparation_is_read_only_and_existing_learning_guard_rejects_second_commit() {
    let fixture = OwnerFixture::new(811, true);
    let slot = canonical_slots(1).pop().unwrap();
    let jobs = [fixture.job(&slot)];
    let phenotype = alife_core::PhenotypeHash([1, 2, 3, 4]);
    let owner = fixture.input.draft.organism_id();
    let mut guard = alife_core::LearningSequenceGuard::new(owner, phenotype);
    let initial = guard.clone();
    let before = fixture.snapshot();
    let mut faults = visits(1);
    faults.spawn_failure = true;
    let prepared = prepare_cpu_rows_inner(&jobs, 2, false, &faults).unwrap();
    assert_once(&faults);
    assert_eq!(guard, initial);
    assert_eq!(fixture.snapshot(), before);
    let context = prepared[0]
        .result
        .as_ref()
        .unwrap()
        .memory_recall
        .cognitive_context()
        .unwrap();
    let key = alife_core::OutcomeCreditReplayKey {
        organism_id: owner,
        phenotype_hash: phenotype,
        sequence_id: context.sequence_id,
    };
    // Exercise the actual unchanged guard used by backend host learning commit.
    // These are CPU guard transitions, not device inference or learning proof.
    let first = guard.validate_next(key).unwrap();
    let stale = guard.validate_next(key).unwrap();
    guard.commit_validated(first).unwrap();
    let committed = guard.clone();
    assert_eq!(
        guard.commit_validated(stale),
        Err(ScaffoldContractError::LearningReplayRejected)
    );
    assert_eq!(
        guard.validate_next(key),
        Err(ScaffoldContractError::LearningReplayRejected)
    );
    assert_eq!(guard, committed);
}
