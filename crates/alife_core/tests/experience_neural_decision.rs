use alife_core::{
    ActionCandidate, ActionCommand, ActionId, ActionKind, ActionTarget, BodySnapshot,
    BrainClassSpec, BrainGenome, BrainScaleTier, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, Confidence, DecisionSnapshot, DevelopmentState, DurationTicks,
    ExperiencePatch, ExperiencePatchBuilder, ExperienceSequenceId, HomeostaticDelta,
    HomeostaticSnapshot, Intensity, LobeKind, NeuralActionSelection, NormalizedScalar, OrganismId,
    PerceptionFrame, PhenotypeHash, PhysicalActionOutcome, PhysicalContactKind, PolicyBackend,
    Pose, PostActionOutcome, PreActionSnapshot, ScaffoldContractError, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, SignedValence,
    Tick, Vec3f, Velocity, WorldEntityId,
};

fn organism() -> OrganismId {
    OrganismId(7)
}

fn sequence_id() -> ExperienceSequenceId {
    ExperienceSequenceId(99)
}

fn phenotype_hash() -> PhenotypeHash {
    PhenotypeHash([11, 22, 33, 44])
}

fn brain_spec() -> BrainClassSpec {
    BrainClassSpec::for_tier(BrainScaleTier::Nano512)
}

fn genome(spec: &BrainClassSpec) -> BrainGenome {
    BrainGenome::scaffold(42, spec.id)
}

fn development(genome: &BrainGenome, tick: Tick) -> DevelopmentState {
    DevelopmentState::new(genome.id, tick, NormalizedScalar::new(0.35).unwrap()).with_enabled_lobes(
        [
            LobeKind::PerceptualIntegration,
            LobeKind::TemporalPredictive,
            LobeKind::ActionPlanning,
        ],
    )
}

fn perception_fixture() -> PerceptionFrame {
    let tick = Tick::new(7);
    let sensory = SensorySnapshot::new(
        organism(),
        tick,
        Vec3f::ZERO,
        SensoryChannels::ZERO,
        Default::default(),
    )
    .unwrap();
    let candidates = vec![
        ActionCandidate::new(
            0,
            ActionId(4),
            ActionKind::Inspect,
            CandidateActionFamily::Inspect,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero(),
            Confidence::new(0.8).unwrap(),
            NormalizedScalar::new(0.1).unwrap(),
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap(),
        ActionCandidate::new(
            1,
            ActionId(101),
            ActionKind::Move,
            CandidateActionFamily::Approach,
            CandidateObservationRef::None,
            ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1.0, 0.0, 2.0))),
            CandidateFeatureVector::zero(),
            Confidence::new(0.9).unwrap(),
            NormalizedScalar::new(0.2).unwrap(),
            DurationTicks::new(2),
            DurationTicks::new(4),
        )
        .unwrap(),
    ];
    PerceptionFrame::new(
        organism(),
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory,
        BodySnapshot {
            pose: Pose::IDENTITY,
            velocity: Velocity::ZERO,
        },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(
            SensorProfile::PrivilegedAffordanceV1,
            SensoryAbiVersion::CURRENT,
            tick,
        )
        .unwrap(),
        Vec::new(),
    )
    .unwrap()
}

fn neural_selection_fixture(frame: &PerceptionFrame, index: usize) -> NeuralActionSelection {
    NeuralActionSelection {
        candidate_index: frame.candidates()[index].candidate_index,
        logit: 0.75,
        confidence: Confidence::new(0.8).unwrap(),
        active_tiles: 12,
        active_synapses: 144,
    }
}

fn command_for_candidate(candidate: &ActionCandidate) -> ActionCommand {
    candidate
        .to_command(organism(), Confidence::new(0.8).unwrap())
        .unwrap()
}

fn neural_pre_action(frame: PerceptionFrame) -> PreActionSnapshot {
    let spec = brain_spec();
    let genome = genome(&spec);
    PreActionSnapshot::from_neural_frame(
        sequence_id(),
        spec.id,
        phenotype_hash(),
        genome.id,
        genome.schema_version,
        development(&genome, frame.tick()),
        frame,
    )
    .unwrap()
}

fn outcome() -> PostActionOutcome {
    PostActionOutcome::new(
        organism(),
        sequence_id(),
        Tick::new(8),
        true,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Moved,
            target_entity: Some(WorldEntityId(55)),
            displacement: Vec3f::new(0.25, 0.0, 0.0),
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.1).unwrap(),
        },
        HomeostaticDelta::zero(),
        SignedValence::new(0.25).unwrap(),
        NormalizedScalar::new(0.0).unwrap(),
        NormalizedScalar::new(0.0).unwrap(),
        SignedValence::new(-0.1).unwrap(),
        NormalizedScalar::new(0.2).unwrap(),
    )
    .unwrap()
}

fn seal_with_decision(
    frame: PerceptionFrame,
    decision: DecisionSnapshot,
) -> Result<ExperiencePatch, ScaffoldContractError> {
    ExperiencePatchBuilder::new(sequence_id())
        .record_pre_action(neural_pre_action(frame))?
        .record_decision(decision)?
        .record_outcome(outcome())?
        .seal()
}

#[test]
fn sealed_patch_binds_gpu_selection_to_the_perception_frame() {
    let frame = perception_fixture();
    let selection = neural_selection_fixture(&frame, 1);
    let decision = DecisionSnapshot::from_neural_selection(
        sequence_id(),
        phenotype_hash(),
        7,
        1,
        &frame,
        selection,
        command_for_candidate(&frame.candidates()[1]),
    )
    .unwrap();
    let patch = seal_with_decision(frame.clone(), decision).unwrap();
    let evidence = patch.decision().neural_evidence().unwrap();

    assert_eq!(
        evidence.base_digest,
        patch.pre_action().base_digest().unwrap()
    );
    assert_eq!(
        evidence.frame_digest,
        patch.pre_action().frame_digest().unwrap()
    );
    assert_eq!(evidence.action_id, frame.candidates()[1].action_id);
    assert_eq!(evidence.action_family, CandidateActionFamily::Approach);
    assert_eq!(
        patch.pre_action().policy_backend(),
        PolicyBackend::NeuralClosedLoopGpu
    );
}

#[test]
fn mismatched_candidate_or_command_cannot_be_sealed() {
    let frame = perception_fixture();
    let selection = neural_selection_fixture(&frame, 1);
    let wrong = command_for_candidate(&frame.candidates()[0]);
    assert!(DecisionSnapshot::from_neural_selection(
        sequence_id(),
        phenotype_hash(),
        7,
        1,
        &frame,
        selection,
        wrong,
    )
    .is_err());

    let wrong_target = ActionCommand::structured(
        organism(),
        frame.candidates()[1].action_id,
        frame.candidates()[1].kind,
        ActionTarget::new(
            Some(WorldEntityId(99)),
            frame.candidates()[1].target.position,
        ),
        Intensity::new(1.0).unwrap(),
        frame.candidates()[1].min_duration,
        Confidence::new(0.8).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(DecisionSnapshot::from_neural_selection(
        sequence_id(),
        phenotype_hash(),
        7,
        1,
        &frame,
        selection,
        wrong_target,
    )
    .is_err());

    let wrong_duration = ActionCommand::structured(
        organism(),
        frame.candidates()[1].action_id,
        frame.candidates()[1].kind,
        frame.candidates()[1].target,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(3),
        Confidence::new(0.8).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(DecisionSnapshot::from_neural_selection(
        sequence_id(),
        phenotype_hash(),
        7,
        1,
        &frame,
        selection,
        wrong_duration,
    )
    .is_err());
}

#[test]
fn patch_sealing_rejects_phenotype_or_digest_mismatch() {
    let frame = perception_fixture();
    let selection = neural_selection_fixture(&frame, 1);
    let decision = DecisionSnapshot::from_neural_selection(
        sequence_id(),
        phenotype_hash(),
        7,
        1,
        &frame,
        selection,
        command_for_candidate(&frame.candidates()[1]),
    )
    .unwrap();
    let mut value = serde_json::to_value(decision).unwrap();
    value["evidence"]["NeuralClosedLoopGpu"]["phenotype_hash"][0] = serde_json::json!(999u64);
    let tampered: DecisionSnapshot = serde_json::from_value(value).unwrap();

    assert!(seal_with_decision(frame, tampered).is_err());
}
