use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, BodySnapshot, CandidateActionFamily,
    CandidateFeatureVector, CandidateObservationRef, Confidence, DurationTicks,
    HomeostaticSnapshot, NormalizedScalar, OrganismId, PerceptionContextBlock,
    PerceptionContextKind, PerceptionFrame, PerceptionFrameDraft, Pose, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, Vec3f,
    Velocity, WorldEntityId, MAX_ACTION_CANDIDATES,
};

fn organism() -> OrganismId {
    OrganismId(1)
}

fn sensory(tick: Tick) -> SensorySnapshot {
    SensorySnapshot::new(
        organism(),
        tick,
        Vec3f::ZERO,
        SensoryChannels::ZERO,
        Default::default(),
    )
    .unwrap()
}

fn privileged_provenance(tick: Tick) -> SensorProfileProvenance {
    SensorProfileProvenance::new(
        SensorProfile::PrivilegedAffordanceV1,
        SensoryAbiVersion::CURRENT,
        tick,
    )
    .unwrap()
}

fn candidate(
    candidate_index: u16,
    action_id: u32,
    kind: ActionKind,
    family: CandidateActionFamily,
) -> ActionCandidate {
    ActionCandidate::new(
        candidate_index,
        ActionId(action_id),
        kind,
        family,
        CandidateObservationRef::None,
        ActionTarget::NONE,
        CandidateFeatureVector::zero(),
        Confidence::new(1.0).unwrap(),
        NormalizedScalar::new(0.1).unwrap(),
        DurationTicks::new(1),
        DurationTicks::new(2),
    )
    .unwrap()
}

fn perception_draft_fixture() -> PerceptionFrameDraft {
    let tick = Tick::new(7);
    PerceptionFrameDraft::new(
        organism(),
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory(tick),
        BodySnapshot {
            pose: Pose::IDENTITY,
            velocity: Velocity::ZERO,
        },
        HomeostaticSnapshot::baseline(tick),
        vec![
            candidate(0, 4, ActionKind::Inspect, CandidateActionFamily::Inspect),
            ActionCandidate::new(
                1,
                ActionId(101),
                ActionKind::Move,
                CandidateActionFamily::Approach,
                CandidateObservationRef::None,
                ActionTarget::new(Some(WorldEntityId(44)), Some(Vec3f::new(1.0, 0.0, 2.0))),
                CandidateFeatureVector::zero(),
                Confidence::new(0.9).unwrap(),
                NormalizedScalar::new(0.2).unwrap(),
                DurationTicks::new(2),
                DurationTicks::new(4),
            )
            .unwrap(),
        ],
        privileged_provenance(tick),
        Vec::new(),
    )
    .unwrap()
}

fn episodic_context_fixture() -> PerceptionContextBlock {
    let mut values = vec![0.0; alife_core::MEMORY_CONTEXT_V1_LANES_PER_CANDIDATE];
    values[0] = 0.25;
    values[1] = -0.5;
    PerceptionContextBlock::try_new(1, PerceptionContextKind::EpisodicCandidateV1, values).unwrap()
}

#[test]
fn frame_validation_enforces_bounds_identity_and_family_compatibility() {
    let tick = Tick::new(7);
    let body = BodySnapshot {
        pose: Pose::IDENTITY,
        velocity: Velocity::ZERO,
    };
    let homeostasis = HomeostaticSnapshot::baseline(tick);

    assert!(PerceptionFrame::new(
        organism(),
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory(tick),
        body,
        homeostasis,
        Vec::new(),
        privileged_provenance(tick),
        Vec::new(),
    )
    .is_err());

    let too_many = (0..=MAX_ACTION_CANDIDATES)
        .map(|index| {
            candidate(
                index as u16,
                100 + index as u32,
                ActionKind::Move,
                CandidateActionFamily::Approach,
            )
        })
        .collect();
    assert!(PerceptionFrame::new(
        organism(),
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory(tick),
        body,
        homeostasis,
        too_many,
        privileged_provenance(tick),
        Vec::new(),
    )
    .is_err());

    assert!(ActionCandidate::new(
        0,
        ActionId(101),
        ActionKind::Interact,
        CandidateActionFamily::Approach,
        CandidateObservationRef::None,
        ActionTarget::NONE,
        CandidateFeatureVector::zero(),
        Confidence::new(1.0).unwrap(),
        NormalizedScalar::new(0.1).unwrap(),
        DurationTicks::new(2),
        DurationTicks::new(1),
    )
    .is_err());

    assert!(PerceptionFrame::new(
        organism(),
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        SensorySnapshot::new(
            organism(),
            Tick::new(8),
            Vec3f::ZERO,
            SensoryChannels::ZERO,
            Default::default(),
        )
        .unwrap(),
        body,
        homeostasis,
        vec![candidate(
            0,
            4,
            ActionKind::Inspect,
            CandidateActionFamily::Inspect,
        )],
        privileged_provenance(tick),
        Vec::new(),
    )
    .is_err());
}

#[test]
fn candidate_feature_digest_excludes_transport_entity_but_frame_digest_binds_it() {
    let draft = perception_draft_fixture();
    let first = draft
        .clone()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let mut changed_candidate = first.candidates()[1];
    changed_candidate.target =
        ActionTarget::new(Some(WorldEntityId(45)), changed_candidate.target.position);
    let changed = PerceptionFrame::new(
        first.organism_id(),
        first.tick(),
        first.sensor_profile(),
        first.sensory().clone(),
        first.body(),
        *first.homeostasis(),
        vec![first.candidates()[0], changed_candidate],
        first.profile_provenance(),
        first.grounded_object_slots().to_vec(),
    )
    .unwrap();

    assert_eq!(
        first.candidates()[1].feature_digest().unwrap(),
        changed.candidates()[1].feature_digest().unwrap()
    );
    assert_ne!(first.base_digest(), changed.base_digest());
    assert_ne!(first.frame_digest(), changed.frame_digest());
}

#[test]
fn tampered_serialized_base_context_or_final_digest_is_rejected() {
    let frame = perception_draft_fixture()
        .finalize(episodic_context_fixture())
        .unwrap();
    let original = serde_json::to_value(frame).unwrap();

    let mut base = original.clone();
    base["base"]["base_digest"][0] = serde_json::json!(u64::MAX);
    let mut context = original.clone();
    context["context"]["canonical_digest"][0] = serde_json::json!(u64::MAX);
    let mut final_digest = original;
    final_digest["frame_digest"][0] = serde_json::json!(u64::MAX);

    for tampered in [base, context, final_digest] {
        assert!(serde_json::from_value::<PerceptionFrame>(tampered).is_err());
    }
}
