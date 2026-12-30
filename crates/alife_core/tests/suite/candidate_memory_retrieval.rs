use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, BodySnapshot, BrainClassSpec, BrainGenome, BrainScaleTier,
    CandidateActionFamily, CandidateObservationRef, Confidence, DecisionSnapshot, DevelopmentState, DriveDelta,
    DriveSnapshot, DurationTicks, EndocrineDelta, EndocrineSnapshot, ExperiencePatch, ExperiencePatchBuilder,
    ExperienceSequenceId, GroundedObjectSlotV1, HomeostaticDelta, HomeostaticSnapshot, LobeKind, MemoryBank,
    MemoryBankConfig, MemoryCompactionPhase, MemorySidecarState, NeuralActionSelection, NormalizedScalar, OrganismId,
    PerceptionFrame, PerceptionFrameDraft, PhenotypeHash, PhysicalActionOutcome, PhysicalContactKind, Pose,
    PostActionOutcome, PreActionSnapshot, ScaffoldContractError, SensorProfile, SensorProfileProvenance,
    SensoryAbiVersion, SensoryChannels, SensorySnapshot, SignedValence, Tick, TrackedObjectId, Validate, Vec3f,
    Velocity, WorldEntityId, MEMORY_LATENT_V1_COUNT, MEMORY_VALUE_V1_COUNT,
};

const ORGANISM: OrganismId = OrganismId(811);
const TICK: Tick = Tick::new(40);

#[path = "candidate_memory_retrieval/outcome_phase.rs"]
mod outcome_phase;

fn slot(slot_index: u16, tracked: u64, distance: f32, color: [f32; 3]) -> GroundedObjectSlotV1 {
    GroundedObjectSlotV1 {
        slot_index,
        tracked_object_id: TrackedObjectId(tracked),
        bearing: [0.2 * (f32::from(slot_index) + 1.0), -0.1],
        distance,
        relative_velocity: [0.0, 0.0, 0.0],
        color,
        material: [0.2, 0.4, 0.6],
        shape: [0.1, 0.5, 0.9],
        chemical: [0.3, 0.0, -0.2],
        contact: 0.0,
        proprioception: [0.0, 0.0],
        temperature: 0.1,
        terrain: [0.5, 0.25],
        confidence: Confidence::new(0.9).unwrap(),
    }
}

fn candidate(slot: &GroundedObjectSlotV1, candidate_index: u16) -> ActionCandidate {
    candidate_for_family(slot, candidate_index, CandidateActionFamily::Ingest)
}

fn candidate_for_family(
    slot: &GroundedObjectSlotV1,
    candidate_index: u16,
    family: CandidateActionFamily,
) -> ActionCandidate {
    let kind = match family {
        CandidateActionFamily::Approach | CandidateActionFamily::Avoid => ActionKind::Move,
        CandidateActionFamily::Contact | CandidateActionFamily::Ingest => ActionKind::Interact,
        CandidateActionFamily::Inspect => ActionKind::Look,
        CandidateActionFamily::Other => ActionKind::Hold,
        _ => unreachable!("fixture uses target-bearing families"),
    };
    ActionCandidate::new(
        candidate_index,
        ActionId(200 + u32::from(candidate_index)),
        kind,
        family,
        CandidateObservationRef::ObjectSlot(slot.slot_index),
        ActionTarget::new(
            Some(WorldEntityId(9_000 + u64::from(candidate_index))),
            Some(Vec3f::new(slot.distance, 0.0, 0.0)),
        ),
        slot.candidate_features().unwrap(),
        Confidence::new(0.9).unwrap(),
        NormalizedScalar::new(0.2).unwrap(),
        DurationTicks::new(1),
        DurationTicks::new(2),
    )
    .unwrap()
}

fn cyan_amber_family_draft() -> PerceptionFrameDraft {
    let slots = vec![slot(0, 71, 0.4, [0.0, 0.8, 0.9]), slot(1, 72, 0.7, [0.9, 0.6, 0.1])];
    let candidates = vec![
        candidate_for_family(&slots[0], 0, CandidateActionFamily::Ingest),
        candidate_for_family(&slots[0], 1, CandidateActionFamily::Avoid),
        candidate_for_family(&slots[1], 2, CandidateActionFamily::Ingest),
    ];
    let sensory = SensorySnapshot::new(ORGANISM, TICK, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
    PerceptionFrameDraft::new(
        ORGANISM,
        TICK,
        SensorProfile::GroundedObjectSlotsV1,
        sensory,
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::new(
            TICK,
            DriveSnapshot { hunger: 0.8, ..DriveSnapshot::baseline() },
            EndocrineSnapshot { learning_modulator: 0.7, ..EndocrineSnapshot::baseline() },
        )
        .unwrap(),
        candidates,
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, TICK).unwrap(),
        slots,
    )
    .unwrap()
}

fn grounded_draft(first_distance: f32) -> PerceptionFrameDraft {
    let slots = vec![slot(0, 71, first_distance, [0.0, 0.8, 0.9]), slot(1, 72, 0.7, [0.9, 0.6, 0.1])];
    let candidates = slots.iter().enumerate().map(|(index, slot)| candidate(slot, index as u16)).collect();
    let sensory = SensorySnapshot::new(ORGANISM, TICK, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
    let drives = DriveSnapshot { hunger: 0.8, ..DriveSnapshot::baseline() };
    let hormones = EndocrineSnapshot { learning_modulator: 0.7, ..EndocrineSnapshot::baseline() };
    PerceptionFrameDraft::new(
        ORGANISM,
        TICK,
        SensorProfile::GroundedObjectSlotsV1,
        sensory,
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::new(TICK, drives, hormones).unwrap(),
        candidates,
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, TICK).unwrap(),
        slots,
    )
    .unwrap()
}

fn empty_bank() -> MemoryBank {
    MemoryBank::new(MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap()).unwrap()
}

#[test]
fn live_recall_checkpoint_preserves_warm_values_and_rejects_a_forged_listener_or_attention() {
    use alife_core::{CognitiveConceptView, CognitiveGapView, RuntimeCognitionCheckpoint};
    let mut bank = empty_bank();
    bank.observe_sealed_patch_runtime(&sequenced_patch(1, 1, 71, 0.4, -0.6, 0.5)).unwrap();
    let first = grounded_draft(0.4);
    let (_, cached) = bank.recall_frame_runtime(&first, &Default::default(), true).unwrap();
    let target = first.grounded_object_slots()[0].tracked_object_id;
    let value = alife_core::NormalizedScalar::new(0.25).unwrap();
    let state = RuntimeCognitionCheckpoint {
        recall: cached.unwrap(),
        last_full_recall_tick: Some(TICK),
        last_summary_tick: Some(TICK),
        last_topology_tick: Some(TICK),
        targets: vec![target],
        object_evidence: [(target, (value, value))].into_iter().collect(),
        drives: DriveSnapshot::baseline().to_array(),
        summary: Some((CognitiveConceptView::default(), CognitiveGapView::default())),
        force_refresh: false,
    };
    state.validate_for(ORGANISM, TICK).unwrap();
    let bytes = serde_json::to_vec(&state).unwrap();
    let restored: RuntimeCognitionCheckpoint = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(restored, state);
    assert_eq!(restored.profile(), Some(first.profile_provenance().identity()));
    assert!(restored.validate_for(OrganismId(ORGANISM.raw() + 1), TICK).is_err());
    let next = grounded_draft(0.48);
    let (warm, _) = bank.recall_frame_runtime(&next, &state.recall, false).unwrap();
    let (resumed, refreshed) = bank.recall_frame_runtime(&next, &restored.recall, false).unwrap();
    assert!(refreshed.is_none());
    assert_eq!(resumed.receipt(), warm.receipt());
    let mut tampered: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    tampered["recall"]["attention"][0]["tracked_object_id"] = serde_json::json!(9999);
    let tampered: RuntimeCognitionCheckpoint = serde_json::from_value(tampered).unwrap();
    assert!(tampered.validate_for(ORGANISM, TICK).is_err());
}

#[test]
fn runtime_recall_reuses_values_but_rebinds_current_decision_keys() {
    let mut bank = empty_bank();
    bank.observe_sealed_patch_runtime(&sequenced_patch(1, 1, 71, 0.4, -0.6, 0.5)).unwrap();
    let first = grounded_draft(0.4);
    let (recall, cache) = bank.recall_frame_runtime(&first, &Default::default(), true).unwrap();
    let cache = cache.unwrap();
    assert!(recall.receipt().runtime_approximate);
    assert!(recall.receipt().similarity_evaluations > 0);
    let changed = grounded_draft(0.45);
    let (cached, refreshed) = bank.recall_frame_runtime(&changed, &cache, false).unwrap();
    assert!(refreshed.is_none());
    assert_eq!(cached.receipt().similarity_evaluations, 0);
    assert_eq!(recall.context().candidates, cached.context().candidates);
    let (frame, finalized) = cached.finalize(changed).unwrap();
    for (key, candidate) in finalized.candidate_keys().iter().zip(frame.candidates()) {
        key.query().validate_against_frame(&frame, candidate).unwrap();
    }
    assert!(!cache.attention_evidence().is_empty());
}

#[test]
fn runtime_recall_mixed_hits_rebuild_in_draft_order_with_social_evidence() {
    let draft = cyan_amber_family_draft();
    let contact = candidate_for_family(&draft.grounded_object_slots()[0], 0, CandidateActionFamily::Contact);
    let observed = draft.clone().with_candidates(vec![contact]).unwrap();
    let mut bank = empty_bank();
    let patch = observation_from_draft(&bank, 1, observed, 0.8, 0.0, |outcome| {
        outcome.physical.contact = PhysicalContactKind::Touch;
        outcome.physical.target_entity = contact.target.entity;
    });
    bank.observe_sealed_patch_runtime(&patch).unwrap();

    // Prime amber then cyan. The new middle action misses between two reordered hits.
    let mut prior = vec![draft.candidates()[2], draft.candidates()[0]];
    prior[0].candidate_index = 0;
    prior[1].candidate_index = 1;
    let first = draft.clone().with_candidates(prior).unwrap();
    let cache = bank.recall_frame_runtime(&first, &Default::default(), true).unwrap().1.unwrap();
    let before = serde_json::to_vec(&cache).unwrap();
    let (mixed, next) = bank.recall_frame_runtime(&draft, &cache, false).unwrap();
    let (full, fresh) = bank.recall_frame_runtime(&draft, &cache, true).unwrap();
    assert_eq!(serde_json::to_vec(&cache).unwrap(), before);
    assert_eq!(mixed.receipt().similarity_evaluations, 1);
    assert_eq!(full.receipt().similarity_evaluations, 2);
    assert_eq!(mixed.context(), full.context());
    assert_eq!(mixed.receipt().context_digest, full.receipt().context_digest);
    let next = next.unwrap();
    assert_eq!(serde_json::to_vec(&next).unwrap(), serde_json::to_vec(&fresh.unwrap()).unwrap());
    assert_eq!(next.attention_evidence(), mixed.attention_evidence_for_draft(&draft).unwrap());
    let entries = &serde_json::to_value(&next).unwrap()["entries"];
    assert!(entries[0]["social_emission"].is_object());
    assert!(entries[1]["social_emission"].is_object());
    assert!(entries[2]["social_emission"].is_null());
    // A matching key whose source no longer exists must fall through to search.
    let empty = empty_bank();
    assert_eq!(
        empty.recall_frame_runtime(&draft, &next, false).unwrap(),
        empty.recall_frame_runtime(&draft, &Default::default(), true).unwrap()
    );
    let (warm, update) = bank.recall_frame_runtime(&draft, &next, false).unwrap();
    assert!(update.is_none());
    assert_eq!(warm.receipt().similarity_evaluations, 0);
    let (frame, recall) = warm.finalize(draft.clone()).unwrap();
    let (expected_frame, expected) = full.finalize(draft).unwrap();
    assert_eq!(frame, expected_frame);
    assert_eq!(recall.candidate_keys(), expected.candidate_keys());
}

#[test]
fn runtime_recall_at_capacity_rejects_foreign_cache_reuse() {
    let draft = grounded_draft(0.4);
    let candidates = (0..alife_core::MAX_ACTION_CANDIDATES)
        .map(|i| candidate(&draft.grounded_object_slots()[i % 2], i as u16))
        .collect();
    let draft = draft.with_candidates(candidates).unwrap();
    let bank = empty_bank();
    let (expected, cache) = bank.recall_frame_runtime(&draft, &Default::default(), true).unwrap();
    let cache = cache.unwrap();
    assert_eq!(cache.attention_evidence().len(), alife_core::MAX_ACTION_CANDIDATES);
    assert_eq!(bank.recall_frame_runtime(&draft, &cache, false).unwrap(), (expected.clone(), None));
    let mut foreign = serde_json::to_value(&cache).unwrap();
    foreign["owner"] = serde_json::json!(ORGANISM.raw() + 1);
    let foreign = serde_json::from_value(foreign).unwrap();
    assert_eq!(bank.recall_frame_runtime(&draft, &foreign, false).unwrap(), (expected, Some(cache)));
}

fn grounded_sidecar(config: MemoryBankConfig) -> MemorySidecarState {
    MemorySidecarState::new_profiled(
        ORGANISM,
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, TICK)
            .unwrap()
            .identity(),
        config,
    )
    .unwrap()
}

fn sequence() -> ExperienceSequenceId {
    ExperienceSequenceId(101)
}

fn neural_decision(frame: &PerceptionFrame, selected_index: usize) -> DecisionSnapshot {
    let candidate = &frame.candidates()[selected_index];
    let selection = NeuralActionSelection {
        candidate_index: candidate.candidate_index,
        logit: 0.75,
        confidence: Confidence::new(0.8).unwrap(),
        active_tiles: 8,
        active_synapses: 64,
    };
    DecisionSnapshot::from_neural_selection(
        sequence(),
        PhenotypeHash([1, 2, 3, 4]),
        9,
        1,
        frame,
        selection,
        candidate.to_command(ORGANISM, Confidence::new(0.8).unwrap()).unwrap(),
    )
    .unwrap()
}

fn pre_action(frame: PerceptionFrame) -> PreActionSnapshot {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let genome = BrainGenome::scaffold(321, spec.id);
    let development = DevelopmentState::new(genome.id, frame.tick(), NormalizedScalar::new(0.5).unwrap())
        .with_enabled_lobes([LobeKind::PerceptualIntegration, LobeKind::TemporalPredictive, LobeKind::ActionPlanning]);
    PreActionSnapshot::from_neural_frame(
        sequence(),
        spec.id,
        PhenotypeHash([1, 2, 3, 4]),
        genome.id,
        genome.schema_version,
        development,
        frame,
    )
    .unwrap()
}

fn outcome() -> PostActionOutcome {
    PostActionOutcome::new(
        ORGANISM,
        sequence(),
        Tick::new(TICK.raw() + 1),
        true,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Consumed,
            target_entity: Some(WorldEntityId(9_000)),
            displacement: Vec3f::ZERO,
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.1).unwrap(),
        },
        HomeostaticDelta::zero(),
        SignedValence::new(0.4).unwrap(),
        NormalizedScalar::new(0.0).unwrap(),
        NormalizedScalar::new(0.0).unwrap(),
        SignedValence::new(0.2).unwrap(),
        NormalizedScalar::new(0.1).unwrap(),
    )
    .unwrap()
}

fn poisoned_outcome() -> PostActionOutcome {
    PostActionOutcome::new(
        ORGANISM,
        sequence(),
        Tick::new(TICK.raw() + 1),
        true,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Consumed,
            target_entity: Some(WorldEntityId(9_000)),
            displacement: Vec3f::ZERO,
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.2).unwrap(),
        },
        HomeostaticDelta {
            drives: DriveDelta {
                hunger: -0.2,
                fear: 0.7,
                pain: 0.9,
                curiosity: -0.1,
                brain_atp: -0.3,
                ..DriveDelta::zero()
            },
            hormones: EndocrineDelta::zero(),
        },
        SignedValence::new(-0.8).unwrap(),
        NormalizedScalar::new(0.1).unwrap(),
        NormalizedScalar::new(0.9).unwrap(),
        SignedValence::new(-0.3).unwrap(),
        NormalizedScalar::new(0.7).unwrap(),
    )
    .unwrap()
}

fn poisoned_cyan_ingest_patch() -> ExperiencePatch {
    let bank = empty_bank();
    let draft = grounded_draft(0.4);
    let (frame, finalized) = bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
    let decision = neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 0).unwrap();
    ExperiencePatchBuilder::new(sequence())
        .record_pre_action(pre_action(frame))
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(poisoned_outcome())
        .unwrap()
        .seal()
        .unwrap()
}

#[test]
fn measured_meal_and_blocked_attempt_keep_biological_value_in_memory() {
    let phenotype = alife_core::CreatureGenome::early_mammal_founder(
        321,
        alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap()
    .express()
    .unwrap();
    let mut hungry = alife_core::BiochemistryState::new(&phenotype, Tick(37)).unwrap();
    hungry.body.set_energy(0.1).unwrap();
    for tick in 38..=40 {
        hungry = hungry.advance(Tick(tick), alife_core::BodyEventDelta::zero(), &phenotype).unwrap();
    }
    for meal in [true, false] {
        let after = hungry
            .advance(
                Tick(41),
                alife_core::BodyEventDelta {
                    nutrition: if meal { 0.6 } else { 0.0 },
                    ..alife_core::BodyEventDelta::zero()
                },
                &phenotype,
            )
            .unwrap();
        let physiology = alife_core::MeasuredPhysiologyTransition::new(hungry, after).unwrap();
        let mut outcome = outcome();
        outcome.success = meal;
        outcome.frustration_delta = NormalizedScalar::new(if meal { 0.0 } else { 1.0 }).unwrap();
        outcome.physical.contact = if meal { PhysicalContactKind::Consumed } else { PhysicalContactKind::None };
        let outcome = outcome.with_measured_physiology(physiology).unwrap();
        assert_eq!(outcome.reward_valence.raw(), 0.0);
        let mut bank = empty_bank();
        let draft = grounded_draft(0.4);
        let (frame, finalized) = bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
        let decision = neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 0).unwrap();
        let patch = ExperiencePatchBuilder::new(sequence())
            .record_pre_action(pre_action(frame))
            .unwrap()
            .record_decision(decision)
            .unwrap()
            .record_outcome(outcome)
            .unwrap()
            .seal()
            .unwrap();
        bank.observe_sealed_patch(&patch).unwrap();
        let recall = bank.recall_frame(&grounded_draft(0.4)).unwrap();
        let recalled = &recall.context().candidates[0];
        if meal {
            assert!(recalled.target_latent[0] < 0.0, "hunger relief stays a negative drive change");
            assert!(recalled.family_value[0] > 0.0, "the remembered experience is positive");
        } else {
            assert!(recalled.family_value[0] < 0.0);
            assert!(recalled.family_value[2] < 0.25, "a blocked attempt is disappointment, not injury");
        }
        let restored: MemoryBank = serde_json::from_value(serde_json::to_value(&bank).unwrap()).unwrap();
        assert_eq!(restored.recall_frame(&grounded_draft(0.4)).unwrap().context(), recall.context());
    }
}

fn sequenced_patch(
    sequence_raw: u64,
    tick_raw: u64,
    tracked_raw: u64,
    distance: f32,
    reward: f32,
    pain: f32,
) -> ExperiencePatch {
    let color = if tracked_raw == 71 { [0.0, 0.8, 0.9] } else { [0.2, 0.5, 0.8] };
    let object = slot(0, tracked_raw, distance, color);
    sequenced_patch_for_object(sequence_raw, tick_raw, object, reward, pain)
}

fn sequenced_patch_for_object(
    sequence_raw: u64,
    tick_raw: u64,
    object: GroundedObjectSlotV1,
    reward: f32,
    pain: f32,
) -> ExperiencePatch {
    observation_patch(
        &empty_bank(),
        sequence_raw,
        tick_raw,
        object,
        CandidateActionFamily::Ingest,
        reward,
        pain,
        |_| {},
    )
}

#[allow(clippy::too_many_arguments)]
fn observation_patch(
    recall_bank: &MemoryBank,
    sequence_raw: u64,
    tick_raw: u64,
    object: GroundedObjectSlotV1,
    family: CandidateActionFamily,
    reward: f32,
    pain: f32,
    edit_outcome: impl FnOnce(&mut PostActionOutcome),
) -> ExperiencePatch {
    let tick = Tick::new(tick_raw);
    let candidate = candidate_for_family(&object, 0, family);
    let sensory = SensorySnapshot::new(ORGANISM, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
    let draft = PerceptionFrameDraft::new(
        ORGANISM,
        tick,
        SensorProfile::GroundedObjectSlotsV1,
        sensory,
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::baseline(tick),
        vec![candidate],
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, tick).unwrap(),
        vec![object],
    )
    .unwrap();
    observation_from_draft(recall_bank, sequence_raw, draft, reward, pain, edit_outcome)
}

fn observation_from_draft(
    recall_bank: &MemoryBank,
    sequence_raw: u64,
    draft: PerceptionFrameDraft,
    reward: f32,
    pain: f32,
    edit_outcome: impl FnOnce(&mut PostActionOutcome),
) -> ExperiencePatch {
    let tick = draft.tick();
    let tick_raw = tick.raw();
    let sequence = ExperienceSequenceId(sequence_raw);
    let tracked_raw = draft.grounded_object_slots().first().map_or(0, |object| object.tracked_object_id.raw());
    let (frame, finalized) = recall_bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
    let selected = &frame.candidates()[0];
    let decision = DecisionSnapshot::from_neural_selection(
        sequence,
        PhenotypeHash([1, 2, 3, 4]),
        sequence_raw,
        (sequence_raw & 1) as u8,
        &frame,
        NeuralActionSelection {
            candidate_index: 0,
            logit: 0.7,
            confidence: Confidence::new(0.8).unwrap(),
            active_tiles: 8,
            active_synapses: 64,
        },
        selected.to_command(ORGANISM, Confidence::new(0.8).unwrap()).unwrap(),
    )
    .unwrap()
    .with_finalized_memory_recall(&frame, &finalized, 0)
    .unwrap();
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let genome = BrainGenome::scaffold(321, spec.id);
    let development = DevelopmentState::new(genome.id, tick, NormalizedScalar::new(0.5).unwrap()).with_enabled_lobes([
        LobeKind::PerceptualIntegration,
        LobeKind::TemporalPredictive,
        LobeKind::ActionPlanning,
    ]);
    let pre_action = PreActionSnapshot::from_neural_frame(
        sequence,
        spec.id,
        PhenotypeHash([1, 2, 3, 4]),
        genome.id,
        genome.schema_version,
        development,
        frame,
    )
    .unwrap();
    let mut outcome = PostActionOutcome::new(
        ORGANISM,
        sequence,
        Tick::new(tick_raw + 1),
        reward >= 0.0,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Consumed,
            target_entity: Some(WorldEntityId(9_000 + tracked_raw)),
            displacement: Vec3f::ZERO,
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.1).unwrap(),
        },
        HomeostaticDelta {
            drives: DriveDelta { pain, fear: pain, brain_atp: -0.1, ..DriveDelta::zero() },
            hormones: EndocrineDelta::zero(),
        },
        SignedValence::new(reward).unwrap(),
        NormalizedScalar::new(if reward < 0.0 { 0.5 } else { 0.0 }).unwrap(),
        NormalizedScalar::new(pain).unwrap(),
        SignedValence::new(-0.1).unwrap(),
        NormalizedScalar::new(pain.max(0.1)).unwrap(),
    )
    .unwrap();
    edit_outcome(&mut outcome);
    ExperiencePatchBuilder::new(sequence)
        .record_pre_action(pre_action)
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(outcome)
        .unwrap()
        .seal()
        .unwrap()
}

fn saturation_run() -> ([u64; 4], usize, u64, u64, u32) {
    let config = MemoryBankConfig::new(4, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap();
    let mut sidecar = grounded_sidecar(config);
    let mut compactions = 0_u32;
    let mut last_update = None;
    for sequence_raw in 1..=10_240_u64 {
        let retained = sequence_raw % 3 == 0;
        let (tracked, distance, reward, pain) = if retained {
            (71, 0.4, -1.0, 1.0)
        } else {
            (10_000 + sequence_raw, 0.2 + (sequence_raw % 5) as f32 * 0.1, 0.1, 0.0)
        };
        last_update = Some(
            sidecar
                .observe_sealed_patch(&sequenced_patch(sequence_raw, sequence_raw * 2, tracked, distance, reward, pain))
                .unwrap(),
        );
        if sequence_raw % 256 == 0 {
            let cycle = u64::from(compactions) + 1;
            let prepared = sidecar.prepare_compaction(cycle, 4, 1).unwrap();
            sidecar.commit_compaction(prepared).unwrap();
            compactions += 1;
        }
    }
    let update = last_update.unwrap();
    let probe = cyan_amber_family_draft();
    let digest = sidecar.recall_frame(&probe).unwrap().receipt().bank_digest;
    (digest, sidecar.bank().len(), update.merge_count, update.eviction_count, compactions)
}

#[test]
fn sealed_neural_decision_accepts_only_its_selected_finalized_memory_key() {
    let bank = empty_bank();
    let draft = grounded_draft(0.4);
    let (frame, finalized) = bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
    let wrong_candidate = neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 1);
    assert!(wrong_candidate.is_err());
    let decision = neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 0).unwrap();
    let key = decision.episodic_key().unwrap();
    assert_eq!(key.query().candidate_index(), 0);
    assert_eq!(key.query().tracked_object_id(), Some(TrackedObjectId(71)));
    assert_eq!(key.final_frame_digest(), frame.frame_digest());
    let key_digest = key.canonical_digest();
    let patch = ExperiencePatchBuilder::new(sequence())
        .record_pre_action(pre_action(frame))
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(outcome())
        .unwrap()
        .seal()
        .unwrap();
    patch.validate_contract().unwrap();
    assert_eq!(patch.decision().episodic_key().unwrap().canonical_digest(), key_digest);
    let roundtrip: alife_core::ExperiencePatch = serde_json::from_value(serde_json::to_value(&patch).unwrap()).unwrap();
    assert_eq!(roundtrip, patch);
}

#[test]
fn poisoned_target_memory_is_candidate_and_target_specific() {
    let mut bank = empty_bank();
    bank.observe_sealed_patch(&poisoned_cyan_ingest_patch()).unwrap();
    let draft = cyan_amber_family_draft();
    let prepared = bank.recall_frame(&draft).unwrap();
    let cyan_ingest = &prepared.context().candidates[0];
    let cyan_avoid = &prepared.context().candidates[1];
    let amber_ingest = &prepared.context().candidates[2];
    assert!(cyan_ingest.family_value[0] < 0.0);
    assert!(cyan_ingest.family_value[2] > 0.0);
    assert_eq!(cyan_avoid.family_value, [0.0; MEMORY_VALUE_V1_COUNT]);
    assert_eq!(cyan_ingest.target_latent, cyan_avoid.target_latent);
    assert!(cyan_avoid.target_latent[2] > 0.0);
    assert_eq!(amber_ingest.family_value, [0.0; MEMORY_VALUE_V1_COUNT]);
    assert_eq!(amber_ingest.target_latent, [0.0; MEMORY_LATENT_V1_COUNT]);
    assert_eq!(bank.len(), 1);
}

#[test]
fn sleep_retains_candidate_evidence_without_filling_the_legacy_lifetime_tier() {
    let config = MemoryBankConfig::new(4, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap();
    let mut sidecar = grounded_sidecar(config);
    let patch = poisoned_cyan_ingest_patch();
    sidecar.observe_sealed_patch_runtime(&patch).unwrap();
    let probe = cyan_amber_family_draft();
    let before = sidecar.recall_frame(&probe).unwrap();
    assert!(before.context().candidates[0].family_value[0] < 0.0);

    // Candidate replay resolves the existing record. Only the legacy ring
    // moves records to a separate lifetime collection.
    let query = patch.decision().episodic_key().unwrap().query();
    let seq = patch.header().sequence_id;
    let mut replay = sidecar.bank().clone();
    let id = replay
        .memory_id_for_sleep_sequence(seq, ORGANISM, query.action_id(), query.action_family(), query.tick())
        .unwrap()
        .unwrap();
    assert_eq!(replay.memory_ids_for_sleep(&[seq], &[id], 4).unwrap(), vec![id]);
    assert_eq!(&replay, sidecar.bank());

    let prepared = sidecar.prepare_compaction(1, 4, 1).unwrap();
    let committed = sidecar.commit_compaction(prepared).unwrap();
    let active = sidecar.export_active_bank().unwrap();
    assert_eq!(committed.record_count, 1);
    assert_eq!(active.records.len(), 1);
    assert_eq!(active.records[0].memory_id_raw, id.raw());
    let bytes = serde_json::to_vec(&active).unwrap();
    let restored = MemorySidecarState::restore_portable(
        sidecar.profile(),
        *sidecar.compaction_checkpoint(),
        serde_json::from_slice(&bytes).unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(restored.compaction_checkpoint().last_committed_cycle_id, Some(1));
    assert_eq!(restored.bank().fast_len(), active.records.len());
    assert_eq!(restored.bank().lifetime_len(), 0);
    assert_eq!(restored.recall_frame(&probe).unwrap().context(), before.context());
}

#[test]
fn compaction_is_prepared_offline_committed_once_and_replay_safe() {
    let config = MemoryBankConfig::new(4, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap();
    let mut sidecar = grounded_sidecar(config);
    sidecar.observe_sealed_patch(&sequenced_patch(1, 2, 71, 0.4, -1.0, 1.0)).unwrap();
    let probe = cyan_amber_family_draft();
    let before_prepare = sidecar.recall_frame(&probe).unwrap().receipt().bank_digest;
    let first = sidecar.prepare_compaction(1, 4, 7).unwrap();
    assert_eq!(sidecar.compaction_checkpoint().next_cycle_id, 2);
    assert!(matches!(sidecar.compaction_checkpoint().phase, MemoryCompactionPhase::Staged { cycle_id: 1, .. }));
    assert_eq!(sidecar.prepare_compaction(1, 4, 8).unwrap_err(), ScaffoldContractError::MemoryCompactionConflict);
    let concurrent_retry = sidecar.prepare_compaction(1, 4, 7).unwrap();
    assert_eq!(sidecar.recall_frame(&probe).unwrap().receipt().bank_digest, before_prepare);
    let receipt = sidecar.commit_compaction(first).unwrap();
    assert_eq!(sidecar.commit_compaction(concurrent_retry).unwrap(), receipt);
    let committed_retry = sidecar.prepare_compaction(1, 4, 7).unwrap();
    assert_eq!(sidecar.commit_compaction(committed_retry).unwrap(), receipt);
    assert_eq!(sidecar.prepare_compaction(1, 4, 8).unwrap_err(), ScaffoldContractError::MemoryCompactionConflict);
    sidecar.observe_sealed_patch(&sequenced_patch(2, 4, 72, 0.7, 0.2, 0.0)).unwrap();
    assert_eq!(sidecar.prepare_compaction(1, 4, 7).unwrap_err(), ScaffoldContractError::MemoryCompactionConflict);
    let second = sidecar.prepare_compaction(2, 4, 7).unwrap();
    assert_eq!(sidecar.commit_compaction(second).unwrap().identity.cycle_id, 2);
}

#[test]
fn saturation_merge_evict_and_compaction_are_bounded_and_deterministic() {
    let first = saturation_run();
    let second = saturation_run();
    assert_eq!(first, second);
    assert_eq!(first.1, 4);
    assert!(first.2 > 0);
    assert!(first.3 > 0);
    assert!(first.4 > 0);
}

#[test]
fn portable_memory_assets_roundtrip_private_indices_and_reject_tampering() {
    let config = MemoryBankConfig::new(4, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap();
    let profile = SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, TICK)
        .unwrap()
        .identity();
    let mut sidecar = MemorySidecarState::new_profiled(ORGANISM, profile, config).unwrap();
    let mut object = slot(0, 71, 0.4, [0.0, 0.8, 0.9]);
    // A valid physical reading can carry signed zero from ordinary arithmetic.
    object.relative_velocity[0] = -0.0;
    sidecar.observe_sealed_patch(&sequenced_patch_for_object(1, 2, object, -1.0, 1.0)).unwrap();
    let before = sidecar.recall_frame(&cyan_amber_family_draft()).unwrap().receipt().bank_digest;
    let active = sidecar.export_active_bank().unwrap();
    // Relative velocity occupies target feature lane 3 (query lane 60).
    assert_eq!(active.records[0].query_feature_bits[60], 0);
    assert_eq!(active.organism_id_raw, ORGANISM.raw());
    assert_eq!(active.profile, profile);
    assert_eq!(active.records.len(), 1);
    assert_eq!(active.records[0].sealed_sequence_id_raw, 1);
    // Existing checkpoint bytes must not acquire a null research extension.
    let wire = serde_json::to_string(&active).unwrap();
    assert!(!wire.contains("predicted_drive_delta_bits"));
    let active: alife_core::PortableMemoryBankAssetV2 = serde_json::from_str(&wire).unwrap();
    assert_eq!(active.schema_version, 2);
    assert_eq!(active.records[0].predicted_drive_delta_bits, None);
    assert_eq!(serde_json::to_string(&active).unwrap(), wire);
    let restored =
        MemorySidecarState::restore_portable(profile, *sidecar.compaction_checkpoint(), active.clone(), None).unwrap();
    assert_eq!(restored.recall_frame(&cyan_amber_family_draft()).unwrap().receipt().bank_digest, before);
    let mut tampered = active;
    tampered.records[0].confidence_bits ^= 1;
    assert_eq!(
        MemorySidecarState::restore_portable(profile, *sidecar.compaction_checkpoint(), tampered, None).unwrap_err(),
        ScaffoldContractError::InvalidMemoryQuery
    );
}

fn routine_movement_patch(bank: &MemoryBank, sequence: u64) -> ExperiencePatch {
    observation_patch(
        bank,
        sequence,
        sequence * 2,
        slot(0, 10_000 + sequence, 0.4, [0.0, 0.8, 0.9]),
        CandidateActionFamily::Approach,
        0.0,
        0.0,
        |outcome| {
            outcome.physical.contact = PhysicalContactKind::Moved;
            outcome.physical.energy_cost = NormalizedScalar::new(0.08).unwrap();
            outcome.homeostatic_delta = HomeostaticDelta {
                drives: DriveDelta { brain_atp: -0.04, curiosity: 0.01, ..DriveDelta::zero() },
                hormones: EndocrineDelta::zero(),
            };
            outcome.energy_delta = SignedValence::new(-0.04).unwrap();
            outcome.prediction_error = NormalizedScalar::new(0.08).unwrap();
        },
    )
}

#[test]
fn boring_ticks_do_not_fill_or_refresh_memory_and_remain_replay_guarded() {
    let mut bank = empty_bank();
    bank.observe_sealed_patch(&sequenced_patch(1, 1, 71, 0.4, -0.8, 0.9)).unwrap();
    let retained = serde_json::to_value(&bank).unwrap()["candidate_store"]["records"].clone();
    let mut last = None;
    for sequence in 2..=300 {
        let patch = routine_movement_patch(&bank, sequence);
        let receipt = bank.observe_sealed_patch(&patch).unwrap();
        assert_eq!(receipt.kind, alife_core::MemoryUpdateKind::IgnoredLowInformation);
        last = Some(patch);
    }
    assert_eq!(bank.len(), 1);
    assert_eq!(serde_json::to_value(&bank).unwrap()["candidate_store"]["records"], retained);
    let snapshot = serde_json::to_vec(&bank).unwrap();
    assert_eq!(bank.observe_sealed_patch(&last.unwrap()).unwrap_err(), ScaffoldContractError::MemoryReplayRejected);
    assert_eq!(serde_json::to_vec(&bank).unwrap(), snapshot);
    let restored: MemoryBank = serde_json::from_slice(&snapshot).unwrap();
    assert_eq!(
        restored.recall_frame(&cyan_amber_family_draft()).unwrap().context(),
        bank.recall_frame(&cyan_amber_family_draft()).unwrap().context()
    );
}

fn probe_for_object(tick: u64, object: GroundedObjectSlotV1) -> PerceptionFrameDraft {
    let patch = sequenced_patch_for_object(10_000_000 + tick, tick, object, 0.0, 0.0);
    let frame = patch.pre_action().perception();
    PerceptionFrameDraft::new(
        ORGANISM,
        frame.tick(),
        frame.sensor_profile(),
        frame.sensory().clone(),
        frame.body(),
        *frame.homeostasis(),
        frame.candidates().to_vec(),
        frame.profile_provenance(),
        frame.grounded_object_slots().to_vec(),
    )
    .unwrap()
}

#[test]
fn perceptual_category_fallback_preserves_individual_poison_and_does_not_equate_fruit() {
    let mut bank = empty_bank();
    for sequence in 1..=3 {
        bank.observe_sealed_patch(&sequenced_patch_for_object(
            sequence,
            sequence,
            slot(0, 100 + sequence, 0.4, [0.0, 0.8, 0.9]),
            0.8,
            0.0,
        ))
        .unwrap();
    }
    let novel = slot(0, 200, 0.4, [0.0, 0.8, 0.9]);
    let recall = bank.recall_frame(&probe_for_object(4, novel)).unwrap();
    assert!(recall.context().candidates[0].family_value[0] > 0.7);
    assert!(recall.context().candidates[0].family_confidence.raw() < 0.8);
    assert_eq!(
        bank.object_familiarity(
            ORGANISM,
            novel.tracked_object_id,
            probe_for_object(4, novel).profile_provenance().identity()
        ),
        0.0,
        "borrowing category evidence cannot create personal familiarity"
    );
    let poison = slot(0, 201, 0.4, [0.0, 0.8, 0.9]);
    bank.observe_sealed_patch(&observation_patch(
        &bank,
        4,
        4,
        poison,
        CandidateActionFamily::Ingest,
        -0.8,
        0.9,
        |_| {},
    ))
    .unwrap();
    let exception = bank.recall_frame(&probe_for_object(5, poison)).unwrap();
    assert!(exception.context().candidates[0].family_value[0] < -0.7);
    assert!(exception.context().candidates[0].family_value[2] > 0.8);
    assert_eq!(exception.context().candidates[0].family_source_count, 1);
    assert_eq!(exception.receipt().candidates[0].family_searched, 1);
    for unrelated in [
        slot(0, 202, 0.4, [0.9, 0.6, 0.1]),
        GroundedObjectSlotV1 { chemical: [-0.8, 0.5, 0.9], ..novel },
        GroundedObjectSlotV1 { shape: [0.9, 0.1, 0.1], ..novel },
    ] {
        let recalled = bank.recall_frame(&probe_for_object(5, unrelated)).unwrap();
        assert_eq!(recalled.context().candidates[0].family_source_count, 0);
        assert_eq!(recalled.context().candidates[0].target_source_count, 0);
    }
    let bytes = serde_json::to_vec(&bank).unwrap();
    let restored: MemoryBank = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(restored.recall_frame(&probe_for_object(5, poison)).unwrap().context(), exception.context());
}

#[path = "candidate_memory_retrieval/executed_actions.rs"]
mod executed_actions;

#[test]
fn expression_capacity_retains_distinct_episodes_without_changing_recall_gain() {
    use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, PhenotypeCompiler};
    let class = BrainCapacityClass::n2048();
    let identity = FoundationGeneticIdentity::new(5, 1, 9, class.id()).unwrap();
    let mut a = CreatureGenome::early_mammal_founder(61, identity).unwrap();
    let mut b = CreatureGenome::early_mammal_founder(62, identity).unwrap();
    for capacity in [4_u32, 16, 256, 512] {
        for parent in [&mut a, &mut b] {
            parent.brain.construction.set_episodic_capacity(capacity).unwrap();
        }
        let child = CreatureGenome::reproduce_with_mutation(&a, &b, 63, false).unwrap();
        let genome = child.express().unwrap().brain_genome;
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar(1.0));
        let brain = PhenotypeCompiler::compile(&genome, &class, &dev, SensorProfile::GroundedTerrainVisionV1).unwrap();
        assert_eq!(brain.cognitive_architecture().memory_candidate_bound(), 0.5);
        let config = MemoryBankConfig::for_newborn(&brain).unwrap();
        assert_eq!(config.capacity, capacity as usize);
        let mut sidecar = grounded_sidecar(config);
        for i in 1..=513_u64 {
            sidecar.observe_sealed_patch(&sequenced_patch(i, 2 * i, 10_000 + i, 0.2, -1.0, 1.0)).unwrap();
        }
        assert_eq!(sidecar.bank().len(), capacity as usize);
        let compact = sidecar.prepare_compaction(1, capacity, 1).unwrap();
        sidecar.commit_compaction(compact).unwrap();
        assert_eq!(sidecar.bank().len(), capacity as usize);
        let active = sidecar.export_active_bank().unwrap();
        let saved = serde_json::to_vec(&active).unwrap();
        let restored = MemorySidecarState::restore_portable(
            sidecar.profile(),
            *sidecar.compaction_checkpoint(),
            serde_json::from_slice(&saved).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(restored.bank().len(), capacity as usize);
    }
}
