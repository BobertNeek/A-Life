use super::*;
use alife_core::{
    AttentionFrame, CandidateFeatureVector, CognitiveContextFrame, SocialAgentSnapshot,
    StableFocusIdentity,
};

fn social_draft(
    objects: Vec<GroundedObjectSlotV1>,
    observed: bool,
    tick: Tick,
) -> PerceptionFrameDraft {
    let mut sensory = SensorySnapshot::new(
        ORGANISM,
        tick,
        Vec3f::ZERO,
        SensoryChannels::ZERO,
        Default::default(),
    )
    .unwrap();
    let mut candidates = vec![ActionCandidate::new(
        0,
        ActionKind::Idle.canonical_id(),
        ActionKind::Idle,
        CandidateActionFamily::Idle,
        CandidateObservationRef::None,
        ActionTarget::new(None, None),
        CandidateFeatureVector([0.0; 24]),
        Confidence::new(0.8).unwrap(),
        NormalizedScalar::new(0.0).unwrap(),
        DurationTicks::new(1),
        DurationTicks::new(1),
    )
    .unwrap()];
    for (index, object) in objects.iter().enumerate() {
        let mut candidate =
            candidate_for_family(object, index as u16 + 1, CandidateActionFamily::Approach);
        candidate.target.entity = Some(WorldEntityId(9000 + index as u64));
        if observed {
            sensory.social_context.nearest_agents[index] = Some(SocialAgentSnapshot {
                agent_id: OrganismId(1000 + index as u64),
                body_entity: candidate.target.entity,
                relative_position: Vec3f::new(object.distance, 0.0, 0.0),
                gaze_direction: Vec3f::ZERO,
                orientation_forward: Vec3f::new(0.0, 1.0, 0.0),
                affinity: SignedValence::ZERO,
                proximity: NormalizedScalar::new(0.9).unwrap(),
            });
        }
        candidates.push(candidate);
    }
    PerceptionFrameDraft::new(
        ORGANISM,
        tick,
        SensorProfile::GroundedObjectSlotsV1,
        sensory,
        BodySnapshot {
            pose: Pose::IDENTITY,
            velocity: Velocity::ZERO,
        },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(
            SensorProfile::GroundedObjectSlotsV1,
            SensoryAbiVersion::CURRENT,
            tick,
        )
        .unwrap(),
        objects,
    )
    .unwrap()
}

fn finalize_social(
    bank: &MemoryBank,
    draft: PerceptionFrameDraft,
    attended: &[u64],
) -> (PerceptionFrame, alife_core::FinalizedMemoryRecall) {
    let recall = bank.recall_frame(&draft).unwrap();
    finalize_prepared_social(recall, draft, attended)
}

fn finalize_prepared_social(
    recall: alife_core::PreparedMemoryRecall,
    draft: PerceptionFrameDraft,
    attended: &[u64],
) -> (PerceptionFrame, alife_core::FinalizedMemoryRecall) {
    let mut attention = AttentionFrame::empty(ORGANISM, sequence(), draft.tick()).unwrap();
    attention.focal_targets = attended
        .iter()
        .map(|id| StableFocusIdentity::TrackedObject(TrackedObjectId(*id)))
        .collect();
    attention.budget_receipt.requested_focal_count = attended.len() as u8;
    attention.budget_receipt.granted_focal_count = attended.len() as u8;
    let mut context = CognitiveContextFrame::empty(ORGANISM, sequence(), draft.tick()).unwrap();
    context.focal.identities = attention.focal_targets.clone();
    context.budget.focal_capacity = attention.budget_receipt.focal_capacity;
    context.attention = attention;
    context.validate_contract().unwrap();
    recall
        .with_cognitive_context(context)
        .unwrap()
        .finalize(draft)
        .unwrap()
}

fn remember(
    bank: &mut MemoryBank,
    seq: u64,
    object: GroundedObjectSlotV1,
    family: CandidateActionFamily,
    value: f32,
) {
    let patch = observation_patch(
        bank,
        seq,
        TICK.raw(),
        object,
        family,
        value,
        0.0,
        |outcome| {
            outcome.physical.contact = PhysicalContactKind::None;
        },
    );
    bank.observe_sealed_patch(&patch).unwrap();
}

#[test]
fn stranger_category_borrowing_and_static_affinity_do_not_create_a_bond() {
    let known = slot(0, 71, 0.4, [0.0, 0.8, 0.9]);
    let stranger = GroundedObjectSlotV1 {
        tracked_object_id: TrackedObjectId(99),
        ..known
    };
    let mut bank = empty_bank();
    remember(&mut bank, 1, known, CandidateActionFamily::Contact, 0.8);
    let mut draft = social_draft(vec![stranger], true, TICK);
    // The existing social label can be positive without personal experience.
    let mut sensory = draft.sensory().clone();
    sensory.social_context.nearest_agents[0]
        .as_mut()
        .unwrap()
        .affinity = SignedValence::new(1.0).unwrap();
    draft = PerceptionFrameDraft::new(
        ORGANISM,
        TICK,
        draft.sensor_profile(),
        sensory,
        draft.body(),
        *draft.homeostasis(),
        draft.candidates().to_vec(),
        draft.profile_provenance(),
        draft.grounded_object_slots().to_vec(),
    )
    .unwrap();
    let (_, recall) = finalize_social(&bank, draft, &[99]);
    assert!(
        recall.context().candidates[1].target_source_count > 0,
        "fixture must borrow category evidence"
    );
    assert!(recall.recognized_social_emission().is_none());
}
