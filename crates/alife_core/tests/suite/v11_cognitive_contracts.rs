use crate::fx::{conf, early_mammal_phenotype, neural_sel, ns, phys, priv_cand, priv_frame, val};
use alife_core::experience::ChannelPhysicalOutcome;
use alife_core::*;

const ORGANISM: OrganismId = OrganismId(7);
const SEQ: ExperienceSequenceId = ExperienceSequenceId(99);

fn context() -> CognitiveContextFrame {
    CognitiveContextFrame::empty(ORGANISM, SEQ, Tick::new(10)).unwrap()
}
fn work() -> CognitiveWorkReceipt {
    CognitiveWorkReceipt {
        neural_updates: 3,
        synapses_evaluated: 2,
        dendritic_ops: 1,
        focal_target_ops: 4,
        memory_ops: 2,
        concept_ops: 1,
        gap_ops: 1,
        prediction_ops: 3,
        structural_ops: 2,
        learning_ops: 1,
        ..CognitiveWorkReceipt::zero()
    }
    .with_computed_total()
    .unwrap()
}

fn bundle() -> MotorCommandBundle {
    let ch = |channel, id, dir, inten, dur, c| {
        ChannelCommand::new(
            channel,
            ActionId(id),
            None,
            dir,
            Intensity::new(inten).unwrap(),
            DurationTicks::new(dur),
            0.0,
            conf(c),
            1,
        )
        .unwrap()
    };
    MotorCommandBundle::new(
        ORGANISM,
        SEQ,
        Tick::new(10),
        vec![
            ch(MotorChannel::Locomotion, 300, Vec3f::new(0.0, 0.0, 1.0), 0.8, 2, 0.9),
            ch(MotorChannel::Vocal, 400, Vec3f::ZERO, 0.4, 1, 0.7),
        ],
    )
    .unwrap()
}

fn joint_outcome() -> JointPhysicalOutcome {
    JointPhysicalOutcome::new(
        phys(PhysicalContactKind::Moved, None, Vec3f::new(0.5, 0.0, 0.0), 0.1),
        vec![MeasuredChannelObservation::new(MotorChannel::Locomotion, true, ns(0.8), Vec3f::new(0.5, 0.0, 0.0))
            .unwrap()],
    )
    .unwrap()
}

fn v12_joint_outcome() -> JointPhysicalOutcome {
    let joint = joint_outcome();
    let exec = joint.execution;
    joint
        .with_channel_outcomes(vec![
            ChannelPhysicalOutcome::new(MotorChannel::Locomotion, exec).unwrap(),
            ChannelPhysicalOutcome::new(MotorChannel::Vocal, phys(PhysicalContactKind::None, None, Vec3f::ZERO, 0.02))
                .unwrap(),
        ])
        .unwrap()
}

fn measured_outcome(joint: JointPhysicalOutcome, v12: bool) -> PostActionOutcome {
    let phenotype = early_mammal_phenotype(0xA0A_2011, 7, 1, BrainClassSpec::for_tier(BrainScaleTier::Standard2048).id);
    let before = BiochemistryState::new(&phenotype, Tick::new(10)).unwrap();
    let after = before.advance(Tick::new(12), BodyEventDelta::zero(), &phenotype).unwrap();
    let base = PostActionOutcome::new(
        ORGANISM,
        SEQ,
        Tick::new(12),
        false,
        joint.execution,
        HomeostaticDelta::zero(),
        val(-0.25),
        ns(0.4),
        ns(0.3),
        val(-0.2),
        ns(0.6),
    )
    .unwrap()
    .with_measured_physiology(MeasuredPhysiologyTransition::new(before, after).unwrap())
    .unwrap();
    if v12 {
        base.with_v12_joint(joint, work()).unwrap()
    } else {
        base.with_v11_joint(joint, work()).unwrap()
    }
}

fn prediction(action: ActionId) -> PredictionTargetReceipt {
    PredictionTargetReceipt::for_successor(
        ORGANISM,
        SEQ,
        action,
        Tick::new(10),
        [1, 2, 3, 4],
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        JointMotorCondition::from_bundle(&bundle()).unwrap(),
        SemanticStateVector::new(vec![0.2, 0.8]).unwrap(),
    )
    .unwrap()
}

fn neural_pre_and_decision(tick: Tick, primary: ActionId) -> (PreActionSnapshot, DecisionSnapshot) {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Standard2048);
    let genome = BrainGenome::scaffold(42, spec.id);
    let (kind, family, target) = if primary == ActionId(400) {
        (ActionKind::Vocalize, CandidateActionFamily::Other, ActionTarget::NONE)
    } else {
        (ActionKind::Move, CandidateActionFamily::Approach, ActionTarget::new(None, Some(Vec3f::new(0.0, 0.0, 1.0))))
    };
    let perception = priv_frame(
        ORGANISM,
        tick,
        Vec3f::new(1.0, 2.0, 3.0),
        vec![priv_cand(0, primary.0, kind, family, target, 0.8, 0.0, 1, 1)],
    );
    let hash = PhenotypeHash([1, 2, 3, 4]);
    let pre = PreActionSnapshot::from_neural_frame(
        SEQ,
        spec.id,
        hash,
        genome.id,
        genome.schema_version,
        DevelopmentState::new(genome.id, Tick::new(1), ns(0.1)),
        perception.clone(),
    )
    .unwrap();
    let cmd = perception.candidates()[0].to_command(ORGANISM, conf(0.8)).unwrap();
    let dec =
        DecisionSnapshot::from_neural_selection(SEQ, hash, 1, 0, &perception, neural_sel(0, 0.75, 0.8), cmd).unwrap();
    (pre, dec)
}

#[test]
fn passive_utterances_count_executed_vocal_channels_once_even_when_another_action_wins() {
    for (primary, vocal_success, joint_success, expected) in [
        (300, Some(true), true, 1),
        (300, Some(true), false, 1),
        (300, Some(false), true, 0),
        (400, Some(false), false, 0),
        (400, Some(true), true, 1),
        (400, None, true, 0),
    ] {
        let mut joint = v12_joint_outcome();
        joint.channel_outcomes.iter_mut().find(|c| c.channel == MotorChannel::Vocal).unwrap().execution_evidence =
            vocal_success
                .map(|s| ExecutedChannelEvidenceV1::new(ActionId(400), None, s, BodyEventDelta::zero()).unwrap());
        let mut outcome = measured_outcome(joint, true);
        outcome.success = joint_success;
        let (pre, dec) = neural_pre_and_decision(Tick::new(10), ActionId(primary));
        let patch = ExperiencePatch::new_with_decision(
            pre,
            dec,
            bundle(),
            outcome,
            prediction(ActionId(primary)),
            work(),
            context(),
        )
        .unwrap();
        let mut stats = PassiveLifeStatistics::new(ORGANISM, Tick::ZERO).unwrap();
        stats.observe_sealed_patch(&patch).unwrap();
        assert_eq!(stats.narration_utterances(), expected, "{primary} / {vocal_success:?} / {joint_success}");
    }
}

#[test]
fn v12_sealed_patch_preserves_channel_identities_and_rejects_v11_relabeling() {
    let (pre11, dec11) = neural_pre_and_decision(Tick::new(10), ActionId(300));
    let v11_digest = ExperiencePatch::new_with_decision(
        pre11,
        dec11,
        bundle(),
        measured_outcome(joint_outcome(), false),
        prediction(ActionId(300)),
        work(),
        context(),
    )
    .unwrap()
    .causal_digest()
    .unwrap();
    let (pre12, dec12) = neural_pre_and_decision(Tick::new(10), ActionId(300));
    let v12_patch = ExperiencePatch::new_with_decision(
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
    assert_eq!(
        serde_json::from_value::<ExperiencePatch>(serde_json::to_value(&v12_patch).unwrap())
            .unwrap()
            .causal_digest()
            .unwrap(),
        v12_digest
    );
    let mut relabeled = serde_json::to_value(&v12_patch).unwrap();
    for path in ["header", "pre_action", "decision", "outcome"] {
        relabeled[path]["abi_version"] = serde_json::json!(ExperiencePatch::V11_ABI_VERSION);
    }
    assert!(serde_json::from_value::<ExperiencePatch>(relabeled).unwrap().validate_contract().is_err());
}
