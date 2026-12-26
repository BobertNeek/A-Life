//! CPU-only contracts for the production runner. No device, provider or neural
//! dispatch is created: device commit atomicity needs the separate GPU suite.
use super::*;
use alife_core::{AttentionSelectionPolicy, HysteresisState, PerceptionFrameDraft, StableFocusIdentity};
use alife_world::HeadlessScenarioBuilder;
use std::sync::atomic::{AtomicUsize, Ordering};

struct OwnerFixture {
    input: CapturedCpuPreparation,
    memory: MemorySidecarState,
    topology: TopologySidecar,
    predictor: GroundedSuccessorPredictor,
}

impl OwnerFixture {
    fn new(owner: u64) -> Self {
        let organism = OrganismId(owner);
        let sensor_profile = SensorProfile::GroundedObjectSlotsV1;
        let mut world = HeadlessScenarioBuilder::new(77_112)
            .agent("agent", organism, Vec3f::ZERO)
            .food("food-a", Vec3f::new(4.0, 0.0, 0.0), 0.8)
            .food("food-b", Vec3f::new(-2.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        super::super::tests::register_sealing_test_organism(&mut world, organism);
        let draft = world
            .perception_frame_draft(organism, Tick::ZERO, sensor_profile, HomeostaticSnapshot::baseline(Tick::ZERO))
            .unwrap();
        assert_eq!(draft.grounded_object_slots().len(), 2);
        let object_b = draft.grounded_object_slots().iter().find(|s| s.bearing[1] < 0.0).unwrap().tracked_object_id;
        let phenotype =
            GpuLiveBrainRuntime::compile_birth(&world, BrainScaleTier::Nano512, sensor_profile, organism).unwrap().0;
        let canonical = world.organism_registry().get(organism).unwrap();
        let tick = Tick::new(1_000);
        let mut neural_receptors = canonical.biochemistry().neural_receptor_frame(canonical.phenotype()).unwrap();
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
            alife_core::SensorProfileProvenance::new(draft.sensor_profile(), SensoryAbiVersion::CURRENT, tick).unwrap(),
            draft.grounded_object_slots().to_vec(),
        )
        .unwrap();
        let memory = GpuLiveBrainRuntime::new_memory_sidecar(organism, &phenotype).unwrap();
        let topology = TopologySidecar::new_profiled(
            organism,
            draft.profile_provenance().identity(),
            TopologicalMapConfig::default(),
        )
        .unwrap();
        let mut predictor = GroundedSuccessorPredictor::with_learning_rate(0.1 + (owner % 5) as f32 * 0.01).unwrap();
        let sequence_id = ExperienceSequenceId(1_001 + owner);
        let candidate = &draft.candidates()[0];
        let command = candidate.to_command(organism, candidate.sensor_confidence).unwrap();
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
        let source = grounded_semantic_state_from_draft(&draft, &predictor).unwrap();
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
        Self {
            input: CapturedCpuPreparation {
                forecast_enabled: true,
                approximate_cache: None,
                canonical: CanonicalPreparationInput {
                    lookahead_enabled: false,
                    alias_evidence: Default::default(),
                    candidate_binding: None,
                    draft,
                    sequence_id,
                    homeostasis,
                    hysteresis: HysteresisState {
                        previous_identity: Some(StableFocusIdentity::TrackedObject(object_b)),
                        retained_ticks: (owner % 7) as u16 + 2,
                        ..HysteresisState::default()
                    },
                    context_limits: ActiveContextLimits::for_brain(&phenotype),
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
        serde_json::json!({
            "input_draft": self.input.canonical.draft,
            "receptors": self.input.canonical.neural_receptors,
            "effects": self.input.canonical.receptor_effects,
            "hysteresis": self.input.canonical.hysteresis,
            "bank": self.memory.export_active_bank().unwrap(),
            "compaction": self.memory.compaction_checkpoint(),
            "topology": self.topology,
            "predictor": self.predictor,
        })
    }
}

fn canonical_slots(count: usize) -> Vec<GpuBrainSlot> {
    let asset = FoundationWeightAsset::decode_canonical(include_bytes!(
        "../../../../assets/founders/scaled-choice-nociceptive-v1/candidate.alife-foundation"
    ))
    .unwrap();
    let m = asset.manifest();
    let identity = FoundationGeneticIdentity::new(
        m.foundation_id().raw(),
        m.foundation_version().raw() as u16,
        m.compatibility_family_id().raw(),
        m.capacity_class_id(),
    )
    .unwrap();
    let ext = alife_core::CognitiveChannelExtensionV1::try_new_v1(
        identity,
        alife_core::ActionCandidateCreditProfileV1::SignedChoiceReadouts,
    )
    .unwrap();
    let candidate = alife_core::Nano512ActionCreditCandidateV2::new_with_cognitive_extension(&asset, ext).unwrap();
    let (phenotype, _) = PhenotypeCompiler::compile_nano512_action_credit_candidate(&candidate).unwrap();
    let mut bucket = alife_gpu_backend::GpuClassBucketPlan::new(BrainCapacityClass::n512(), count as u32).unwrap();
    (0..count)
        .map(|i| {
            let slot = bucket.insert_phenotype(i as u32, 1, &phenotype).unwrap();
            assert_eq!(slot.decoder_input_stride(), 54);
            slot
        })
        .collect()
}

fn assert_same_trace(actual: &CpuPreparationOutcome, expected: &CpuPreparationOutcome) {
    assert_eq!(actual.result, expected.result);
    assert_eq!(actual.stage, expected.stage);
    assert_eq!(actual.hysteresis, expected.hysteresis);
}

fn visits(count: usize) -> PreparationFaults {
    PreparationFaults { visits: (0..count).map(|_| AtomicUsize::new(0)).collect(), ..Default::default() }
}

#[test]
fn parallel_sidecar_updates_skip_missing_owners_without_shifting_the_roster() {
    let mut owners = BTreeMap::from([(1, 0), (2, 0), (4, 0), (7, 0), (11, 0)]);
    {
        let mut sidecar = ordered_sidecars(&mut owners);
        let mut work = [2, 3, 4, 5, 6, 7, 8, 9].map(|id| (id, sidecar(OrganismId(id))));
        run_parallel_mut(&mut work, 2, |(id, entry)| {
            if let Some(value) = entry {
                **value = *id;
            }
        });
    }
    assert_eq!(owners, BTreeMap::from([(1, 0), (2, 2), (4, 4), (7, 7), (11, 0)]));
}

#[test]
fn one_owner_early_or_late_failure_does_not_corrupt_other_rows_or_hysteresis() {
    let fixtures: Vec<_> = (0..8).map(|i| OwnerFixture::new(3 + i * 7)).collect();
    let slots = canonical_slots(fixtures.len());
    let before: Vec<_> = fixtures.iter().map(OwnerFixture::snapshot).collect();
    let good_jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();
    let expected = prepare_cpu_rows(&good_jobs, 1, false).unwrap();
    let mut fallback = visits(good_jobs.len());
    fallback.spawn_failure = true;
    let serial = prepare_cpu_rows_inner(&good_jobs, 4, false, &fallback).unwrap();
    assert!(fallback.visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
    for (actual, expected) in serial.iter().zip(&expected) {
        assert_same_trace(actual, expected);
    }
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
            assert!(faults.visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
            for (i, row) in actual.iter().enumerate() {
                assert_same_trace(row, &serial[i]);
                if i != failing {
                    assert_same_trace(row, &expected[i]);
                }
            }
            let failed = &actual[failing];
            assert_eq!(failed.result, Err(ScaffoldContractError::BrainOwnershipMismatch));
            assert_eq!(failed.stage, if late { "GPU memory upload" } else { "baseline recall" });
            assert_eq!(failed.hysteresis, late.then_some(expected[failing].hysteresis).flatten());
        }
    }
    assert_eq!(fixtures.iter().map(OwnerFixture::snapshot).collect::<Vec<_>>(), before);
}

#[test]
fn preparation_panics_roll_back_the_real_staged_tick_wrapper() {
    struct TestAuthority {
        world: HeadlessWorld,
        residents: BTreeMap<u64, ResidentCognition>,
    }
    impl LiveAuthorityOwner for TestAuthority {
        fn world_and_residents(&mut self) -> (&mut HeadlessWorld, &mut BTreeMap<u64, ResidentCognition>) {
            (&mut self.world, &mut self.residents)
        }
    }
    let fixtures: Vec<_> = (0..8).map(|i| OwnerFixture::new(1 + i * 3)).collect();
    let slots = canonical_slots(fixtures.len());
    let jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();
    let mut authority = TestAuthority {
        world: HeadlessScenarioBuilder::new(8).food("food", Vec3f::ZERO, 0.8).build().unwrap(),
        residents: BTreeMap::new(),
    };
    let initial = authority.world.canonical_signature_digest().unwrap();
    for panic_row in [0, 4] {
        let mut faults = visits(jobs.len());
        faults.panic_row = Some(panic_row);
        let continuation = AtomicUsize::new(0);
        let (result, _) = tick_with_sleep_progress_inner(&mut authority, false, |owner| {
            owner.world.try_advance_tick().unwrap();
            assert_ne!(owner.world.canonical_signature_digest().unwrap(), initial);
            let prepared = prepare_cpu_rows_inner(&jobs, 2, false, &faults)?;
            continuation.fetch_add(1, Ordering::Relaxed);
            Ok::<_, ScaffoldContractError>(prepared.len())
        });
        assert_eq!(result, Err(ScaffoldContractError::InvalidDecisionEvidence));
        assert_eq!(continuation.load(Ordering::Relaxed), 0);
        assert_eq!(authority.world.tick(), Tick::ZERO);
        assert_eq!(authority.world.canonical_signature_digest().unwrap(), initial);
    }
}

#[test]
fn run_parallel_map_with_chunk_local_preserves_order_and_accumulates_all_items() {
    for len in [0usize, 1, 2, 3, 4, 7, 16, 50] {
        let items: Vec<u64> = (1..=len as u64).collect();
        let expected: Vec<u64> = items.iter().map(|v| v * 3 + 1).collect();
        let expected_sum: u64 = items.iter().sum();
        for workers in [1usize, 2, 4, 7] {
            let mut total = 0_u64;
            let mut visited = Vec::new();
            let actual = run_parallel_map_with_chunk_local(
                &items,
                workers,
                |&v, local: &mut (u64, Vec<u64>)| {
                    local.0 = local.0.saturating_add(v);
                    local.1.push(v);
                    v * 3 + 1
                },
                |(sum, rows)| {
                    total = total.saturating_add(sum);
                    visited.extend(rows);
                },
            );
            assert_eq!(actual, expected, "order mismatch for len={len} workers={workers}");
            assert_eq!(visited, items, "measurement order mismatch for len={len} workers={workers}");
            assert_eq!(total, expected_sum, "sum mismatch for len={len} workers={workers}");
        }
    }
}

#[test]
fn parallel_cpu_preparation_reports_task_timings_without_double_counts_and_matches_serial_outputs() {
    for approximate in [false, true] {
        let mut fixtures: Vec<_> = (0..8).map(|i| OwnerFixture::new(5 + i * 11)).collect();
        if approximate {
            for f in &mut fixtures {
                f.input.approximate_cache = Some(std::sync::Arc::default());
            }
        }
        let slots = canonical_slots(fixtures.len());
        let jobs: Vec<_> = fixtures.iter().zip(&slots).map(|(f, s)| f.job(s)).collect();

        let serial_off = prepare_cpu_rows(&jobs, 1, false).unwrap();
        let serial_on = prepare_cpu_rows(&jobs, 1, true).unwrap();
        let parallel_off = prepare_cpu_rows(&jobs, 4, false).unwrap();
        let parallel_on = prepare_cpu_rows(&jobs, 4, true).unwrap();

        for i in 0..jobs.len() {
            assert_same_trace(&serial_off[i], &serial_on[i]);
            assert_same_trace(&serial_off[i], &parallel_off[i]);
            assert_same_trace(&serial_off[i], &parallel_on[i]);
            assert_eq!(serial_off[i].timing, CpuPreparationTiming::default());
            assert_eq!(parallel_off[i].timing, CpuPreparationTiming::default());
        }

        // Accumulate across multiple rounds so even sub-microsecond stages exceed coarse QPC ticks.
        let mut parallel_sum = CpuPreparationTiming::default();
        for _ in 0..8 {
            let rows = prepare_cpu_rows(&jobs, 4, true).unwrap();
            for row in &rows {
                assert!(row.result.is_ok());
                let t = &row.timing;
                assert!(
                    t.baseline_recall_task_ns
                        .saturating_add(t.baseline_context_task_ns)
                        .saturating_add(t.baseline_attention_evidence_task_ns)
                        <= t.episodic_retrieval_task_ns,
                    "episodic leaves exceeded parent: {t:?}"
                );
                assert!(
                    t.routed_recall_task_ns
                        .saturating_add(t.routed_context_task_ns)
                        .saturating_add(t.cognitive_projection_task_ns)
                        .saturating_add(t.routed_finalize_task_ns)
                        .saturating_add(t.routed_validate_task_ns)
                        <= t.topology_concept_task_ns,
                    "topology leaves exceeded parent: {t:?}"
                );
                if approximate {
                    // Single runtime recall belongs exclusively to episodic_retrieval, never routed_recall.
                    assert_eq!(t.routed_recall_task_ns, 0, "approximate cognition double-counted routed_recall: {t:?}");
                    assert_eq!(t.baseline_recall_task_ns, t.episodic_retrieval_task_ns);
                }
                parallel_sum.accumulate(t);
            }
        }
        assert!(parallel_sum.episodic_retrieval_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
        assert!(parallel_sum.attention_context_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
        assert!(parallel_sum.topology_concept_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
        assert!(parallel_sum.gpu_upload_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
        assert!(parallel_sum.baseline_recall_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
        assert!(parallel_sum.cognitive_projection_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
        assert!(parallel_sum.routed_finalize_task_ns > 0, "approximate={approximate} {parallel_sum:?}");
    }
}
