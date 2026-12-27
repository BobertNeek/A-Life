use alife_core::experience::ChannelPhysicalOutcome;
use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, BiochemistryState, BodyEventDelta, BodySnapshot,
    BrainClassSpec, BrainGenome, BrainScaleTier, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, ChannelCommand, CognitiveContextFrame, CognitiveWorkReceipt, Confidence, CreatureGenome,
    DevelopmentState, DurationTicks, ExperiencePatch, ExperienceSequenceId, FoundationGeneticIdentity,
    HomeostaticDelta, HomeostaticSnapshot, Intensity, JointMotorCondition, JointPhysicalOutcome,
    MeasuredChannelObservation, MeasuredPhysiologyTransition, MemoryExpectancySnapshot, MotorChannel,
    MotorCommandBundle, NormalizedScalar, OrganismId, PerceptionFrame, PhysicalActionOutcome, PhysicalContactKind,
    Pose, PostActionOutcome, PredictionTargetReceipt, SemanticStateVector, SensorProfile, SensorProfileProvenance,
    SensoryAbiVersion, SensoryChannels, SensorySnapshot, SignedValence, Tick, Validate, Vec3f, Velocity,
    WeightSplitContract,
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

fn measured_outcome(joint: JointPhysicalOutcome) -> PostActionOutcome {
    PostActionOutcome::new(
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
    .unwrap()
    .with_v11_joint(joint, work())
    .unwrap()
}

fn measured_v12_outcome(joint: JointPhysicalOutcome) -> PostActionOutcome {
    PostActionOutcome::new(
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
    .unwrap()
    .with_v12_joint(joint, work())
    .unwrap()
}

fn prediction() -> PredictionTargetReceipt {
    PredictionTargetReceipt::for_successor(
        organism(),
        sequence(),
        ActionId(300),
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

fn legacy_pre_action(tick: Tick) -> alife_core::PreActionSnapshot {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Standard2048);
    let genome = BrainGenome::scaffold(42, spec.id);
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
            ActionId(300),
            ActionKind::Move,
            CandidateActionFamily::Approach,
            CandidateObservationRef::None,
            ActionTarget::new(None, Some(Vec3f::new(0.0, 0.0, 1.0))),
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
    alife_core::PreActionSnapshot::from_heuristic_frame(
        sequence(),
        perception,
        spec.clone(),
        genome.clone(),
        DevelopmentState::new(genome.id, Tick::new(1), NormalizedScalar::new(0.1).unwrap()),
        WeightSplitContract::for_brain_class(
            spec.id,
            spec.max_active_synapses,
            spec.max_active_microtiles,
            genome.genetic_prior_seed,
        )
        .unwrap(),
        MemoryExpectancySnapshot::neutral(),
    )
    .unwrap()
}

#[test]
fn passive_utterances_count_executed_vocal_channels_once_even_when_another_action_wins() {
    use alife_core::{ExecutedChannelEvidenceV1, PassiveLifeStatistics};

    // The fixture's compatibility action is either locomotion (300) or
    // vocalization (400). Neither its identity nor the joint result tells us
    // whether the vocal channel actually succeeded.
    for (primary, vocal_success, joint_success, expected) in [
        (300, Some(true), true, 1),
        (300, Some(true), false, 1),
        (300, Some(false), true, 0), // Ancillary speech rejected on cooldown.
        (400, Some(false), false, 0),
        (400, Some(true), true, 1),
        (400, None, true, 0), // Older recordings lack channel evidence.
    ] {
        let mut joint = v12_joint_outcome();
        let vocal = joint.channel_outcomes.iter_mut().find(|c| c.channel == MotorChannel::Vocal).unwrap();
        vocal.execution_evidence = vocal_success.map(|succeeded| {
            ExecutedChannelEvidenceV1::new(ActionId(400), None, succeeded, BodyEventDelta::zero()).unwrap()
        });
        let mut outcome = measured_v12_outcome(joint);
        outcome.success = joint_success;
        let mut target = prediction();
        target.decision = ActionId(primary);
        let patch =
            ExperiencePatch::new_v12(legacy_pre_action(Tick::new(10)), bundle(), outcome, target, work(), context())
                .unwrap();
        let mut stats = PassiveLifeStatistics::new(organism(), Tick::ZERO).unwrap();
        stats.observe_sealed_patch(&patch).unwrap();
        assert_eq!(stats.narration_utterances(), expected, "{primary} / {vocal_success:?} / {joint_success}");
    }
}

#[test]
fn v12_sealed_patch_preserves_channel_identities_and_rejects_v11_relabeling() {
    let v11_patch = ExperiencePatch::new_v11(
        legacy_pre_action(Tick::new(10)),
        bundle(),
        measured_outcome(joint_outcome()),
        prediction(),
        work(),
        context(),
    )
    .unwrap();
    let v11_digest = v11_patch.causal_digest().unwrap();
    let v11_roundtrip: ExperiencePatch = serde_json::from_value(serde_json::to_value(&v11_patch).unwrap()).unwrap();
    assert_eq!(v11_roundtrip.causal_digest().unwrap(), v11_digest);
    let v12_joint = v12_joint_outcome();
    let v12_patch = ExperiencePatch::new_v12(
        legacy_pre_action(Tick::new(10)),
        bundle(),
        measured_v12_outcome(v12_joint.clone()),
        prediction(),
        work(),
        context(),
    )
    .unwrap();
    let v12_digest = v12_patch.causal_digest().unwrap();
    assert_eq!(v12_patch.header().abi_version, ExperiencePatch::V12_ABI_VERSION);
    assert_ne!(v12_digest, v11_digest);
    let decoded: ExperiencePatch = serde_json::from_value(serde_json::to_value(&v12_patch).unwrap()).unwrap();
    assert_eq!(decoded.header(), v12_patch.header());
    assert_eq!(decoded.selected_bundle(), v12_patch.selected_bundle());
    assert_eq!(decoded.prediction_target(), v12_patch.prediction_target());
    assert_eq!(decoded.cognitive_work(), v12_patch.cognitive_work());
    assert_eq!(decoded.outcome(), v12_patch.outcome());
    assert_eq!(decoded.causal_digest().unwrap(), v12_digest);
    assert_eq!(decoded.header().organism_id, organism());
    assert_eq!(decoded.header().sequence_id, sequence());
    assert_eq!(decoded.header().world_tick, Tick::new(10));
    assert_eq!(decoded.outcome().outcome_tick, Tick::new(12));
    assert_eq!(
        decoded
            .outcome()
            .joint
            .as_ref()
            .unwrap()
            .channel_outcomes
            .iter()
            .map(|outcome| outcome.channel)
            .collect::<Vec<_>>(),
        vec![MotorChannel::Locomotion, MotorChannel::Vocal]
    );
    let mut relabeled = serde_json::to_value(&v12_patch).unwrap();
    for path in ["header", "pre_action", "decision", "outcome"] {
        relabeled[path]["abi_version"] = serde_json::json!(ExperiencePatch::V11_ABI_VERSION);
    }
    let relabeled: ExperiencePatch = serde_json::from_value(relabeled).unwrap();
    assert!(relabeled.validate_contract().is_err());
}

#[test]
fn legacy_header_cannot_downgrade_nested_context_evidence() {
    let patches = [
        ExperiencePatch::new_v11(
            legacy_pre_action(Tick::new(10)),
            bundle(),
            measured_outcome(joint_outcome()),
            prediction(),
            work(),
            context(),
        )
        .unwrap(),
        ExperiencePatch::new_v12(
            legacy_pre_action(Tick::new(10)),
            bundle(),
            measured_v12_outcome(v12_joint_outcome()),
            prediction(),
            work(),
            context(),
        )
        .unwrap(),
    ];
    for patch in patches {
        let original_digest = patch.causal_digest().unwrap();
        let original_bytes = serde_json::to_vec(&patch).unwrap();
        let roundtrip: ExperiencePatch = serde_json::from_slice(&original_bytes).unwrap();
        assert_eq!(serde_json::to_vec(&roundtrip).unwrap(), original_bytes);
        assert_eq!(roundtrip.causal_digest().unwrap(), original_digest);
        for part in ["header", "pre_action", "decision", "outcome"] {
            let mut value = serde_json::to_value(&patch).unwrap();
            value[part]["abi_version"] = serde_json::json!(ExperiencePatch::ABI_VERSION);
            if part == "header" {
                // The old branch only inspected these outer optional fields,
                // allowing the still-contextual nested evidence to survive.
                value.as_object_mut().unwrap().remove("prediction_target");
                value.as_object_mut().unwrap().remove("cognitive_work");
            }
            // Rejection at decoding is also fail-closed.
            if let Ok(downgraded) = serde_json::from_value::<ExperiencePatch>(value) {
                assert!(downgraded.validate_contract().is_err(), "part: {part}");
                assert!(downgraded.causal_digest().is_err(), "part: {part}");
            }
        }
    }
}
