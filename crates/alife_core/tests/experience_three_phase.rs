use alife_core::{
    heuristic_baseline_arbitrate, ActionArbitrationConfig, ActionCandidate, ActionId, ActionKind,
    ActionProposal, ActionTarget, BodySnapshot, BrainClassSpec, BrainGenome, BrainScaleTier,
    CandidateActionFamily, CandidateFeatureVector, CandidateObservationRef, Confidence,
    DevelopmentState, DurationTicks, ExperiencePatchBuilder, ExperienceSequenceId,
    HomeostaticDelta, HomeostaticSnapshot, Intensity, LobeKind, MemoryExpectancySnapshot,
    NormalizedScalar, OrganismId, PerceptionFrame, PhysicalActionOutcome, PhysicalContactKind,
    Pose, PostActionOutcome, ScaffoldContractError, SensorProfile, SensorProfileProvenance,
    SensoryAbiVersion, SensoryChannels, SensorySnapshot, SignedValence, Tick, Vec3f, Velocity,
    WeightSplitContract, WorldEntityId,
};

fn organism() -> OrganismId {
    OrganismId(7)
}

fn sequence() -> ExperienceSequenceId {
    ExperienceSequenceId(99)
}

fn brain_spec() -> BrainClassSpec {
    BrainClassSpec::for_tier(BrainScaleTier::Standard2048)
}

fn genome(spec: &BrainClassSpec) -> BrainGenome {
    BrainGenome::scaffold(42, spec.id)
}

fn development(genome: &BrainGenome) -> DevelopmentState {
    DevelopmentState::new(
        genome.id,
        Tick::new(120),
        NormalizedScalar::new(0.35).unwrap(),
    )
    .with_enabled_lobes([
        LobeKind::PerceptualIntegration,
        LobeKind::TemporalPredictive,
        LobeKind::ActionPlanning,
    ])
}

fn weight_split(spec: &BrainClassSpec, genome: &BrainGenome) -> WeightSplitContract {
    WeightSplitContract::for_brain_class(
        spec.id,
        spec.max_active_synapses,
        spec.max_active_microtiles,
        genome.genetic_prior_seed,
    )
    .unwrap()
}

fn sensory(tick: Tick, organism_id: OrganismId) -> SensorySnapshot {
    SensorySnapshot::new(
        organism_id,
        tick,
        Vec3f::new(1.0, 2.0, 3.0),
        SensoryChannels::default(),
        Default::default(),
    )
    .unwrap()
}

fn pre_action_at(tick: Tick, organism_id: OrganismId) -> alife_core::PreActionSnapshot {
    let spec = brain_spec();
    let genome = genome(&spec);
    let body = BodySnapshot {
        pose: Pose::IDENTITY,
        velocity: Velocity::ZERO,
    };
    let homeostasis = HomeostaticSnapshot::baseline(tick);
    let perception = PerceptionFrame::new(
        organism_id,
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory(tick, organism_id),
        body,
        homeostasis,
        vec![
            ActionCandidate::new(
                0,
                ActionId(300),
                ActionKind::Move,
                CandidateActionFamily::Approach,
                CandidateObservationRef::None,
                ActionTarget::new(Some(WorldEntityId(1)), Some(Vec3f::new(0.0, 0.0, 1.0))),
                CandidateFeatureVector::zero(),
                Confidence::new(0.8).unwrap(),
                NormalizedScalar::new(0.0).unwrap(),
                DurationTicks::new(4),
                DurationTicks::new(4),
            )
            .unwrap(),
            ActionCandidate::new(
                1,
                ActionId(400),
                ActionKind::Interact,
                CandidateActionFamily::Contact,
                CandidateObservationRef::None,
                ActionTarget::new(Some(WorldEntityId(2)), Some(Vec3f::new(0.0, 0.0, 1.0))),
                CandidateFeatureVector::zero(),
                Confidence::new(0.8).unwrap(),
                NormalizedScalar::new(0.0).unwrap(),
                DurationTicks::new(4),
                DurationTicks::new(4),
            )
            .unwrap(),
        ],
        SensorProfileProvenance::new(
            SensorProfile::PrivilegedAffordanceV1,
            SensoryAbiVersion::CURRENT,
            tick,
        )
        .unwrap(),
        Vec::new(),
    )
    .unwrap();
    alife_core::PreActionSnapshot::from_heuristic_frame(
        sequence(),
        perception,
        spec.clone(),
        genome.clone(),
        development(&genome),
        weight_split(&spec, &genome),
        MemoryExpectancySnapshot::neutral(),
    )
    .unwrap()
}

fn proposal(
    action_id: u32,
    kind: ActionKind,
    score: f32,
    target: Option<WorldEntityId>,
) -> ActionProposal {
    ActionProposal::new(
        ActionId::new(action_id).unwrap(),
        kind,
        score,
        Confidence::new(0.8).unwrap(),
        None,
        0b101,
        ActionTarget::new(target, Some(Vec3f::new(0.0, 0.0, 1.0))),
        NormalizedScalar::new(0.5).unwrap(),
    )
    .unwrap()
    .with_intensity(Intensity::new(0.7).unwrap())
}

fn decision_at(tick: Tick, organism_id: OrganismId) -> alife_core::DecisionSnapshot {
    let proposals = vec![
        proposal(300, ActionKind::Move, 0.35, Some(WorldEntityId(1))),
        proposal(400, ActionKind::Interact, 0.75, Some(WorldEntityId(2))),
    ];
    let decision = heuristic_baseline_arbitrate(
        organism_id,
        &proposals,
        ActionArbitrationConfig {
            default_duration_ticks: DurationTicks::new(4),
            ..ActionArbitrationConfig::default()
        },
    )
    .unwrap();

    alife_core::DecisionSnapshot::from_action_decision(sequence(), tick, proposals, decision)
        .unwrap()
}

fn outcome_at(tick: Tick, organism_id: OrganismId) -> PostActionOutcome {
    PostActionOutcome::new(
        organism_id,
        sequence(),
        tick,
        true,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Touch,
            target_entity: Some(WorldEntityId(2)),
            displacement: Vec3f::new(0.0, 0.0, 0.25),
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.1).unwrap(),
        },
        HomeostaticDelta::zero(),
        SignedValence::new(0.25).unwrap(),
        NormalizedScalar::new(0.05).unwrap(),
        NormalizedScalar::new(0.0).unwrap(),
        SignedValence::new(-0.1).unwrap(),
        NormalizedScalar::new(0.2).unwrap(),
    )
    .unwrap()
}

#[test]
fn builder_rejects_missing_and_unordered_phases() {
    assert_eq!(
        ExperiencePatchBuilder::new(sequence()).seal(),
        Err(ScaffoldContractError::MissingPhaseData)
    );

    assert_eq!(
        ExperiencePatchBuilder::new(sequence())
            .record_decision(decision_at(Tick::new(10), organism())),
        Err(ScaffoldContractError::UnorderedExperiencePhase)
    );

    assert_eq!(
        ExperiencePatchBuilder::new(sequence())
            .record_pre_action(pre_action_at(Tick::new(10), organism()))
            .unwrap()
            .record_outcome(outcome_at(Tick::new(11), organism())),
        Err(ScaffoldContractError::UnorderedExperiencePhase)
    );
}

#[test]
fn mismatched_creature_ids_and_non_monotonic_ticks_are_rejected() {
    assert_eq!(
        ExperiencePatchBuilder::new(sequence())
            .record_pre_action(pre_action_at(Tick::new(10), organism()))
            .unwrap()
            .record_decision(decision_at(Tick::new(9), organism())),
        Err(ScaffoldContractError::NonMonotonicTick)
    );

    assert_eq!(
        ExperiencePatchBuilder::new(sequence())
            .record_pre_action(pre_action_at(Tick::new(10), organism()))
            .unwrap()
            .record_decision(decision_at(Tick::new(10), OrganismId(8))),
        Err(ScaffoldContractError::MismatchedCreatureId)
    );
}
