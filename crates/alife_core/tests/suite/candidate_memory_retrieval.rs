use crate::fx::{conf, default_pre_action, early_mammal_phenotype, empty_bank, neural_sel, ns, phys, seal_patch, val};
use alife_core::*;

const ORGANISM: OrganismId = OrganismId(811);
const TICK: Tick = Tick::new(40);
const HASH: PhenotypeHash = PhenotypeHash([1, 2, 3, 4]);
const SEQ: ExperienceSequenceId = ExperienceSequenceId(101);

#[path = "candidate_memory_retrieval/executed_actions.rs"]
mod executed_actions;
#[path = "candidate_memory_retrieval/outcome_phase.rs"]
mod outcome_phase;

fn slot(slot_index: u16, tracked: u64, distance: f32, color: [f32; 3]) -> GroundedObjectSlotV1 {
    GroundedObjectSlotV1 {
        slot_index,
        tracked_object_id: TrackedObjectId(tracked),
        bearing: [0.2 * (f32::from(slot_index) + 1.0), -0.1],
        distance,
        relative_velocity: [0.0; 3],
        color,
        material: [0.2, 0.4, 0.6],
        shape: [0.1, 0.5, 0.9],
        chemical: [0.3, 0.0, -0.2],
        contact: 0.0,
        proprioception: [0.0; 2],
        temperature: 0.1,
        terrain: [0.5, 0.25],
        confidence: conf(0.9),
    }
}

fn candidate_for_family(slot: &GroundedObjectSlotV1, idx: u16, family: CandidateActionFamily) -> ActionCandidate {
    let kind = match family {
        CandidateActionFamily::Approach | CandidateActionFamily::Avoid => ActionKind::Move,
        CandidateActionFamily::Contact | CandidateActionFamily::Ingest => ActionKind::Interact,
        CandidateActionFamily::Inspect => ActionKind::Look,
        _ => ActionKind::Hold,
    };
    ActionCandidate::new(
        idx,
        ActionId(200 + u32::from(idx)),
        kind,
        family,
        CandidateObservationRef::ObjectSlot(slot.slot_index),
        ActionTarget::new(Some(WorldEntityId(9_000 + u64::from(idx))), Some(Vec3f::new(slot.distance, 0.0, 0.0))),
        slot.candidate_features().unwrap(),
        conf(0.9),
        ns(0.2),
        DurationTicks::new(1),
        DurationTicks::new(2),
    )
    .unwrap()
}

fn make_draft(
    tick: Tick,
    homeostasis: HomeostaticSnapshot,
    slots: Vec<GroundedObjectSlotV1>,
    candidates: Vec<ActionCandidate>,
) -> PerceptionFrameDraft {
    let sensory = SensorySnapshot::new(ORGANISM, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
    PerceptionFrameDraft::new(
        ORGANISM,
        tick,
        SensorProfile::GroundedObjectSlotsV1,
        sensory,
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        homeostasis,
        candidates,
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, tick).unwrap(),
        slots,
    )
    .unwrap()
}

fn hungry_homeostasis() -> HomeostaticSnapshot {
    HomeostaticSnapshot::new(
        TICK,
        DriveSnapshot { hunger: 0.8, ..DriveSnapshot::baseline() },
        EndocrineSnapshot { learning_modulator: 0.7, ..EndocrineSnapshot::baseline() },
    )
    .unwrap()
}

fn cyan_amber_family_draft() -> PerceptionFrameDraft {
    let slots = vec![slot(0, 71, 0.4, [0.0, 0.8, 0.9]), slot(1, 72, 0.7, [0.9, 0.6, 0.1])];
    let cands = vec![
        candidate_for_family(&slots[0], 0, CandidateActionFamily::Ingest),
        candidate_for_family(&slots[0], 1, CandidateActionFamily::Avoid),
        candidate_for_family(&slots[1], 2, CandidateActionFamily::Ingest),
    ];
    make_draft(TICK, hungry_homeostasis(), slots, cands)
}

fn grounded_draft(first_distance: f32) -> PerceptionFrameDraft {
    let slots = vec![slot(0, 71, first_distance, [0.0, 0.8, 0.9]), slot(1, 72, 0.7, [0.9, 0.6, 0.1])];
    let cands = slots
        .iter()
        .enumerate()
        .map(|(i, s)| candidate_for_family(s, i as u16, CandidateActionFamily::Ingest))
        .collect();
    make_draft(TICK, hungry_homeostasis(), slots, cands)
}

fn neural_decision(frame: &PerceptionFrame, idx: usize) -> DecisionSnapshot {
    let c = &frame.candidates()[idx];
    DecisionSnapshot::from_neural_selection(
        SEQ,
        HASH,
        9,
        1,
        frame,
        neural_sel(c.candidate_index, 0.75, 0.8),
        c.to_command(ORGANISM, conf(0.8)).unwrap(),
    )
    .unwrap()
}

fn outcome() -> PostActionOutcome {
    PostActionOutcome::new(
        ORGANISM,
        SEQ,
        Tick::new(TICK.raw() + 1),
        true,
        phys(PhysicalContactKind::Consumed, Some(WorldEntityId(9_000)), Vec3f::ZERO, 0.1),
        HomeostaticDelta::zero(),
        val(0.4),
        ns(0.0),
        ns(0.0),
        val(0.2),
        ns(0.1),
    )
    .unwrap()
}

fn sequenced_patch(seq: u64, tick: u64, tracked: u64, distance: f32, reward: f32, pain: f32) -> ExperiencePatch {
    let color = if tracked == 71 { [0.0, 0.8, 0.9] } else { [0.2, 0.5, 0.8] };
    sequenced_patch_for_object(seq, tick, slot(0, tracked, distance, color), reward, pain)
}

fn sequenced_patch_for_object(
    seq: u64,
    tick: u64,
    object: GroundedObjectSlotV1,
    reward: f32,
    pain: f32,
) -> ExperiencePatch {
    observation_patch(&empty_bank(), seq, tick, object, CandidateActionFamily::Ingest, reward, pain, |_| {})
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
    let cand = candidate_for_family(&object, 0, family);
    observation_from_draft(
        recall_bank,
        sequence_raw,
        make_draft(tick, HomeostaticSnapshot::baseline(tick), vec![object], vec![cand]),
        reward,
        pain,
        edit_outcome,
    )
}

fn observation_from_draft(
    recall_bank: &MemoryBank,
    sequence_raw: u64,
    draft: PerceptionFrameDraft,
    reward: f32,
    pain: f32,
    edit_outcome: impl FnOnce(&mut PostActionOutcome),
) -> ExperiencePatch {
    let (tick, seq) = (draft.tick(), ExperienceSequenceId(sequence_raw));
    let tracked_raw = draft.grounded_object_slots().first().map_or(0, |o| o.tracked_object_id.raw());
    let (frame, finalized) = recall_bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        seq,
        HASH,
        sequence_raw,
        (sequence_raw & 1) as u8,
        &frame,
        neural_sel(0, 0.7, 0.8),
        frame.candidates()[0].to_command(ORGANISM, conf(0.8)).unwrap(),
    )
    .unwrap()
    .with_finalized_memory_recall(&frame, &finalized, 0)
    .unwrap();
    let pre = default_pre_action(seq, BrainScaleTier::Nano512, HASH, 321, 0.5, frame);
    let mut out = PostActionOutcome::new(
        ORGANISM,
        seq,
        Tick::new(tick.raw() + 1),
        reward >= 0.0,
        phys(PhysicalContactKind::Consumed, Some(WorldEntityId(9_000 + tracked_raw)), Vec3f::ZERO, 0.1),
        HomeostaticDelta {
            drives: DriveDelta { pain, fear: pain, brain_atp: -0.1, ..DriveDelta::zero() },
            hormones: EndocrineDelta::zero(),
        },
        val(reward),
        ns(if reward < 0.0 { 0.5 } else { 0.0 }),
        ns(pain),
        val(-0.1),
        ns(pain.max(0.1)),
    )
    .unwrap();
    edit_outcome(&mut out);
    seal_patch(seq, pre, decision, out).unwrap()
}

fn probe_for_object(tick: u64, object: GroundedObjectSlotV1) -> PerceptionFrameDraft {
    let tick = Tick::new(tick);
    let cand = candidate_for_family(&object, 0, CandidateActionFamily::Ingest);
    make_draft(tick, HomeostaticSnapshot::baseline(tick), vec![object], vec![cand])
}

#[test]
fn live_recall_checkpoint_preserves_warm_values_and_rejects_a_forged_listener_or_attention() {
    let mut bank = empty_bank();
    bank.observe_sealed_patch_runtime(&sequenced_patch(1, 1, 71, 0.4, -0.6, 0.5)).unwrap();
    let first = grounded_draft(0.4);
    let (_, cached) = bank.recall_frame_runtime(&first, &Default::default(), true).unwrap();
    let (target, value) = (first.grounded_object_slots()[0].tracked_object_id, ns(0.25));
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
    assert_eq!((&restored, restored.profile()), (&state, Some(first.profile_provenance().identity())));
    assert!(restored.validate_for(OrganismId(ORGANISM.raw() + 1), TICK).is_err());
    let next = grounded_draft(0.48);
    let (warm, _) = bank.recall_frame_runtime(&next, &state.recall, false).unwrap();
    let (resumed, refreshed) = bank.recall_frame_runtime(&next, &restored.recall, false).unwrap();
    assert!(refreshed.is_none() && resumed.receipt() == warm.receipt());
    let mut tampered: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    tampered["recall"]["attention"][0]["tracked_object_id"] = serde_json::json!(9999);
    assert!(serde_json::from_value::<RuntimeCognitionCheckpoint>(tampered)
        .unwrap()
        .validate_for(ORGANISM, TICK)
        .is_err());
}

#[test]
fn measured_meal_and_blocked_attempt_keep_biological_value_in_memory() {
    let phenotype = early_mammal_phenotype(321, 10, 7, BrainCapacityClass::N512_ID);
    let mut hungry = BiochemistryState::new(&phenotype, Tick(37)).unwrap();
    hungry.body.set_energy(0.1).unwrap();
    for tick in 38..=40 {
        hungry = hungry.advance(Tick(tick), BodyEventDelta::zero(), &phenotype).unwrap();
    }
    for meal in [true, false] {
        let after = hungry
            .advance(
                Tick(41),
                BodyEventDelta { nutrition: if meal { 0.6 } else { 0.0 }, ..BodyEventDelta::zero() },
                &phenotype,
            )
            .unwrap();
        let mut out = outcome();
        out.success = meal;
        out.frustration_delta = ns(if meal { 0.0 } else { 1.0 });
        out.physical.contact = if meal { PhysicalContactKind::Consumed } else { PhysicalContactKind::None };
        let out = out.with_measured_physiology(MeasuredPhysiologyTransition::new(hungry, after).unwrap()).unwrap();
        assert_eq!(out.reward_valence.raw(), 0.0);
        let mut bank = empty_bank();
        let draft = grounded_draft(0.4);
        let (frame, finalized) = bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
        let decision = neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 0).unwrap();
        let patch =
            seal_patch(SEQ, default_pre_action(SEQ, BrainScaleTier::Nano512, HASH, 321, 0.5, frame), decision, out)
                .unwrap();
        bank.observe_sealed_patch(&patch).unwrap();
        let recall = bank.recall_frame(&grounded_draft(0.4)).unwrap();
        let r = &recall.context().candidates[0];
        if meal {
            assert!(r.target_latent[0] < 0.0 && r.family_value[0] > 0.0);
        } else {
            assert!(r.family_value[0] < 0.0 && r.family_value[2] < 0.25);
        }
        let restored: MemoryBank = serde_json::from_value(serde_json::to_value(&bank).unwrap()).unwrap();
        assert_eq!(restored.recall_frame(&grounded_draft(0.4)).unwrap().context(), recall.context());
    }
}

#[test]
fn sealed_neural_decision_accepts_only_its_selected_finalized_memory_key() {
    let bank = empty_bank();
    let draft = grounded_draft(0.4);
    let (frame, finalized) = bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
    assert!(neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 1).is_err());
    let decision = neural_decision(&frame, 0).with_finalized_memory_recall(&frame, &finalized, 0).unwrap();
    let key = decision.episodic_key().unwrap();
    assert_eq!(
        (key.query().candidate_index(), key.query().tracked_object_id(), key.final_frame_digest()),
        (0, Some(TrackedObjectId(71)), frame.frame_digest())
    );
    let key_digest = key.canonical_digest();
    let patch =
        seal_patch(SEQ, default_pre_action(SEQ, BrainScaleTier::Nano512, HASH, 321, 0.5, frame), decision, outcome())
            .unwrap();
    patch.validate_contract().unwrap();
    assert_eq!(patch.decision().episodic_key().unwrap().canonical_digest(), key_digest);
    assert_eq!(serde_json::from_value::<ExperiencePatch>(serde_json::to_value(&patch).unwrap()).unwrap(), patch);
}

#[test]
fn portable_memory_assets_roundtrip_private_indices_and_reject_tampering() {
    let config = MemoryBankConfig::new(4, 64, 4, 0.72, conf(0.0)).unwrap();
    let profile = SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, TICK)
        .unwrap()
        .identity();
    let mut sidecar = MemorySidecarState::new_profiled(ORGANISM, profile, config).unwrap();
    let mut object = slot(0, 71, 0.4, [0.0, 0.8, 0.9]);
    object.relative_velocity[0] = -0.0;
    sidecar.observe_sealed_patch(&sequenced_patch_for_object(1, 2, object, -1.0, 1.0)).unwrap();
    let before = sidecar.recall_frame(&cyan_amber_family_draft()).unwrap().receipt().bank_digest;
    let active = sidecar.export_active_bank().unwrap();
    assert_eq!(
        (
            active.records[0].query_feature_bits[60],
            active.organism_id_raw,
            active.profile,
            active.records.len(),
            active.records[0].sealed_sequence_id_raw
        ),
        (0, ORGANISM.raw(), profile, 1, 1)
    );
    let wire = serde_json::to_string(&active).unwrap();
    let active: PortableMemoryBankAssetV2 = serde_json::from_str(&wire).unwrap();
    assert_eq!((active.schema_version, serde_json::to_string(&active).unwrap()), (2, wire));
    let restored =
        MemorySidecarState::restore_portable(profile, *sidecar.compaction_checkpoint(), active.clone(), None).unwrap();
    assert_eq!(restored.recall_frame(&cyan_amber_family_draft()).unwrap().receipt().bank_digest, before);
    let mut tampered = active;
    tampered.records[0].confidence_bits ^= 1;
    assert_eq!(
        MemorySidecarState::restore_portable(profile, *sidecar.compaction_checkpoint(), tampered, None).unwrap_err(),
        ContractError::InvalidMemoryQuery
    );
}

#[test]
fn perceptual_category_fallback_preserves_individual_poison_and_does_not_equate_fruit() {
    let mut bank = empty_bank();
    for s in 1..=3 {
        bank.observe_sealed_patch(&sequenced_patch_for_object(s, s, slot(0, 100 + s, 0.4, [0.0, 0.8, 0.9]), 0.8, 0.0))
            .unwrap();
    }
    let novel = slot(0, 200, 0.4, [0.0, 0.8, 0.9]);
    let recall = bank.recall_frame(&probe_for_object(4, novel)).unwrap();
    assert!(
        recall.context().candidates[0].family_value[0] > 0.7
            && recall.context().candidates[0].family_confidence.raw() < 0.8
    );
    assert_eq!(
        bank.object_familiarity(
            ORGANISM,
            novel.tracked_object_id,
            probe_for_object(4, novel).profile_provenance().identity()
        ),
        0.0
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
    assert!(
        exception.context().candidates[0].family_value[0] < -0.7
            && exception.context().candidates[0].family_value[2] > 0.8
    );
    assert_eq!(
        (exception.context().candidates[0].family_source_count, exception.receipt().candidates[0].family_searched),
        (1, 1)
    );
    for unrelated in [
        slot(0, 202, 0.4, [0.9, 0.6, 0.1]),
        GroundedObjectSlotV1 { chemical: [-0.8, 0.5, 0.9], ..novel },
        GroundedObjectSlotV1 { shape: [0.9, 0.1, 0.1], ..novel },
    ] {
        let r = bank.recall_frame(&probe_for_object(5, unrelated)).unwrap();
        assert_eq!(
            (r.context().candidates[0].family_source_count, r.context().candidates[0].target_source_count),
            (0, 0)
        );
    }
    let restored: MemoryBank = serde_json::from_slice(&serde_json::to_vec(&bank).unwrap()).unwrap();
    assert_eq!(restored.recall_frame(&probe_for_object(5, poison)).unwrap().context(), exception.context());
}
