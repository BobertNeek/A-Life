use alife_core::experience::ChannelPhysicalOutcome;
use alife_core::{
    ActionCandidate, ActionCommand, ActionId, ActionKind, ActionTarget, BiochemistryState, BodyEventDelta,
    BodySnapshot, BrainClassSpec, BrainGenome, BrainScaleTier, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, ChannelCommand, CognitiveContextFrame, CognitiveWorkReceipt, Confidence, CreatureGenome,
    DecisionSnapshot, DevelopmentState, DurationTicks, ExperiencePatch, ExperienceSequenceId,
    FoundationGeneticIdentity, HomeostaticDelta, HomeostaticSnapshot, Intensity, JointMotorCondition,
    JointPhysicalOutcome, MeasuredChannelObservation, MeasuredPhysiologyTransition, MotorChannel, MotorCommandBundle,
    NeuralActionSelection, NormalizedScalar, OrganismId, PerceptionFrame, PhenotypeHash, PhysicalActionOutcome,
    PhysicalContactKind, Pose, PostActionOutcome, PredictionTargetReceipt, SemanticStateVector, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, SignedValence, Tick, Validate, Vec3f,
    Velocity,
};

fn organism() -> OrganismId {
    OrganismId(7)
}

fn sequence() -> ExperienceSequenceId {
    ExperienceSequenceId(99)
}

fn context() -> CognitiveContextFrame {
    CognitiveContextFrame::empty(organism(), sequence(), Tick::new(10)).unwrap()
}

fn bundle() -> MotorCommandBundle {
    MotorCommandBundle::new(
        organism(),
        sequence(),
        Tick::new(10),
        vec![
            ChannelCommand::new(
                MotorChannel::Locomotion,
                ActionId(300),
                None,
                Vec3f::new(0.0, 0.0, 1.0),
                Intensity::new(0.8).unwrap(),
                DurationTicks::new(2),
                0.0,
                Confidence::new(0.9).unwrap(),
                1,
            )
            .unwrap(),
            ChannelCommand::new(
                MotorChannel::Vocal,
                ActionId(400),
                None,
                Vec3f::ZERO,
                Intensity::new(0.4).unwrap(),
                DurationTicks::new(1),
                0.0,
                Confidence::new(0.7).unwrap(),
                1,
            )
            .unwrap(),
        ],
    )
    .unwrap()
}

fn joint_outcome() -> JointPhysicalOutcome {
    JointPhysicalOutcome::new(
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Moved,
            target_entity: None,
            displacement: Vec3f::new(0.5, 0.0, 0.0),
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.1).unwrap(),
        },
        vec![MeasuredChannelObservation::new(
            MotorChannel::Locomotion,
            true,
            NormalizedScalar::new(0.8).unwrap(),
            Vec3f::new(0.5, 0.0, 0.0),
        )
        .unwrap()],
    )
    .unwrap()
}

fn v12_joint_outcome() -> JointPhysicalOutcome {
    let joint = joint_outcome();
    let execution = joint.execution;
    joint
        .with_channel_outcomes(vec![
            ChannelPhysicalOutcome::new(MotorChannel::Locomotion, execution).unwrap(),
            ChannelPhysicalOutcome::new(
                MotorChannel::Vocal,
                PhysicalActionOutcome {
                    contact: PhysicalContactKind::None,
                    target_entity: None,
                    displacement: Vec3f::ZERO,
                    collision_normal: None,
                    energy_cost: NormalizedScalar::new(0.02).unwrap(),
                },
            )
            .unwrap(),
        ])
        .unwrap()
}

fn measured_physiology() -> MeasuredPhysiologyTransition {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Standard2048);
    let phenotype =
        CreatureGenome::early_mammal_founder(0xA0A_2011, FoundationGeneticIdentity::new(7, 1, 1, spec.id).unwrap())
            .unwrap()
            .express()
            .unwrap();
    let before = BiochemistryState::new(&phenotype, Tick::new(10)).unwrap();
    let after = before.advance(Tick::new(12), BodyEventDelta::zero(), &phenotype).unwrap();
    MeasuredPhysiologyTransition::new(before, after).unwrap()
}

fn measured_outcome(joint: JointPhysicalOutcome, v12: bool) -> PostActionOutcome {
    let base = PostActionOutcome::new(
        organism(),
        sequence(),
        Tick::new(12),
        false,
        joint.execution,
        HomeostaticDelta::zero(),
        SignedValence::new(-0.25).unwrap(),
        NormalizedScalar::new(0.4).unwrap(),
        NormalizedScalar::new(0.3).unwrap(),
        SignedValence::new(-0.2).unwrap(),
        NormalizedScalar::new(0.6).unwrap(),
    )
    .unwrap()
    .with_measured_physiology(measured_physiology())
    .unwrap();
    if v12 { base.with_v12_joint(joint, work()).unwrap() } else { base.with_v11_joint(joint, work()).unwrap() }
}

fn prediction(action: ActionId) -> PredictionTargetReceipt {
    PredictionTargetReceipt::for_successor(
        organism(),
        sequence(),
        action,
        Tick::new(10),
        [1, 2, 3, 4],
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        JointMotorCondition::from_bundle(&bundle()).unwrap(),
        SemanticStateVector::new(vec![0.2, 0.8]).unwrap(),
    )
    .unwrap()
}

fn work() -> CognitiveWorkReceipt {
    CognitiveWorkReceipt::from_counters(3, 2, 1, 4, 2, 1, 1, 3, 0, 2, 1, 0).unwrap()
}

fn neural_pre_and_decision(
    tick: Tick,
    primary: ActionId,
) -> (alife_core::PreActionSnapshot, DecisionSnapshot) {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Standard2048);
    let genome = BrainGenome::scaffold(42, spec.id);
    let (kind, family, target) = if primary == ActionId(400) {
        (ActionKind::Vocalize, CandidateActionFamily::Vocalize, ActionTarget::NONE)
    } else {
        (ActionKind::Move, CandidateActionFamily::Approach, ActionTarget::new(None, Some(Vec3f::new(0.0, 0.0, 1.0))))
    };
    let perception = PerceptionFrame::new(
        organism(),
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        SensorySnapshot::new(
            organism(),
            tick,
            Vec3f::new(1.0, 2.0, 3.0),
            SensoryChannels::default(),
            Default::default(),
        )
        .unwrap(),
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::baseline(tick),
        vec![ActionCandidate::new(
            0,
            primary,
            kind,
            family,
            CandidateObservationRef::None,
            target,
            CandidateFeatureVector::zero(),
            Confidence::new(0.8).unwrap(),
            NormalizedScalar::new(0.0).unwrap(),
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap()],
        SensorProfileProvenance::new(SensorProfile::PrivilegedAffordanceV1, SensoryAbiVersion::CURRENT, tick).unwrap(),
        Vec::new(),
    )
    .unwrap();
    let hash = PhenotypeHash([1, 2, 3, 4]);
    let pre = alife_core::PreActionSnapshot::from_neural_frame(
        sequence(),
        spec.id,
        hash,
        genome.id,
        genome.schema_version,
        DevelopmentState::new(genome.id, Tick::new(1), NormalizedScalar::new(0.1).unwrap()),
        perception.clone(),
    )
    .unwrap();
    let sel = NeuralActionSelection::new(0, 0.75, Confidence::new(0.8).unwrap()).unwrap();
    let cmd = ActionCommand::structured(
        organism(),
        primary,
        kind,
        target,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.8).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let dec = DecisionSnapshot::from_neural_selection(sequence(), hash, 1, 0, &perception, sel, cmd).unwrap();
    (pre, dec)
}

#[test]
fn passive_utterances_count_executed_vocal_channels_once_even_when_another_action_wins() {
    use alife_core::{ExecutedChannelEvidenceV1, PassiveLifeStatistics};

    for (primary, vocal_success, joint_success, expected) in [
        (300, Some(true), true, 1),
        (300, Some(true), false, 1),
        (300, Some(false), true, 0),
        (400, Some(false), false, 0),
        (400, Some(true), true, 1),
        (400, None, true, 0),
    ] {
        let mut joint = v12_joint_outcome();
        let vocal = joint.channel_outcomes.iter_mut().find(|c| c.channel == MotorChannel::Vocal).unwrap();
        vocal.execution_evidence = vocal_success.map(|succeeded| {
            ExecutedChannelEvidenceV1::new(ActionId(400), None, succeeded, BodyEventDelta::zero()).unwrap()
        });
        let mut outcome = measured_outcome(joint, true);
        outcome.success = joint_success;
        let (pre, dec) = neural_pre_and_decision(Tick::new(10), ActionId(primary));
        let patch = ExperiencePatch::new_v12_with_decision(
            pre,
            dec,
            bundle(),
            outcome,
            prediction(ActionId(primary)),
            work(),
            context(),
        )
        .unwrap();
        let mut stats = PassiveLifeStatistics::new(organism(), Tick::ZERO).unwrap();
        stats.observe_sealed_patch(&patch).unwrap();
        assert_eq!(stats.narration_utterances(), expected, "{primary} / {vocal_success:?} / {joint_success}");
    }
}

#[test]
fn v12_sealed_patch_preserves_channel_identities_and_rejects_v11_relabeling() {
    let (pre11, dec11) = neural_pre_and_decision(Tick::new(10), ActionId(300));
    let v11_patch = ExperiencePatch::new_v11_with_decision(
        pre11,
        dec11,
        bundle(),
        measured_outcome(joint_outcome(), false),
        prediction(ActionId(300)),
        work(),
        context(),
    )
    .unwrap();
    let v11_digest = v11_patch.causal_digest().unwrap();
    let (pre12, dec12) = neural_pre_and_decision(Tick::new(10), ActionId(300));
    let v12_patch = ExperiencePatch::new_v12_with_decision(
        pre12,
        dec12,
        bundle(),
        measured_outcome(v12_joint_outcome(), true),
        prediction(ActionId(300)),
        work(),
        context(),
    )
    .unwrap();
    let v12_digest = v12_patch.causal_digest().unwrap();
    assert_eq!(v12_patch.header().abi_version, ExperiencePatch::V12_ABI_VERSION);
    assert_ne!(v12_digest, v11_digest);
    let decoded: ExperiencePatch = serde_json::from_value(serde_json::to_value(&v12_patch).unwrap()).unwrap();
    assert_eq!(decoded.causal_digest().unwrap(), v12_digest);
    let mut relabeled = serde_json::to_value(&v12_patch).unwrap();
    for path in ["header", "pre_action", "decision", "outcome"] {
        relabeled[path]["abi_version"] = serde_json::json!(ExperiencePatch::V11_ABI_VERSION);
    }
    let relabeled: ExperiencePatch = serde_json::from_value(relabeled).unwrap();
    assert!(relabeled.validate_contract().is_err());
}
