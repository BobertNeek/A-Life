//! Storage fixtures exercise production recall without inventing a World life.
use super::*;
use alife_core::experience::ChannelPhysicalOutcome;

fn movement_draft(tick: u64, object: GroundedObjectSlotV1) -> PerceptionFrameDraft {
    probe_for_object(tick, object)
        .with_candidates(vec![candidate_for_family(&object, 0, CandidateActionFamily::Approach)])
        .unwrap()
}

fn sealed_movement(
    bank: &MemoryBank,
    sequence: u64,
    draft: PerceptionFrameDraft,
    channel: MotorChannel,
    contact: PhysicalContactKind,
    displacement: Vec3f,
    succeeded: bool,
) -> ExperiencePatch {
    let basis = observation_from_draft(bank, sequence, draft, 0.0, 0.0, |_| {});
    let (frame, selected, seq) =
        (basis.pre_action().perception(), &basis.decision().selected_action, ExperienceSequenceId(sequence));
    let bundle = MotorCommandBundle::new(
        ORGANISM,
        seq,
        frame.tick(),
        vec![channel_command_for_action(channel, selected).unwrap()],
    )
    .unwrap();
    let body = BodyEventDelta::zero();
    let physical =
        phys(contact, (contact == PhysicalContactKind::Blocked).then_some(WorldEntityId(8765)), displacement, 0.01);
    let receipt = ChannelPhysicalOutcome::new(channel, physical)
        .unwrap()
        .with_execution_evidence(
            ExecutedChannelEvidenceV1::new(selected.action_id, selected.target_entity, succeeded, body).unwrap(),
        )
        .unwrap();
    let joint = JointPhysicalOutcome::new(physical, Vec::new()).unwrap().with_channel_outcomes(vec![receipt]).unwrap();
    let physiology = early_mammal_phenotype(321, 10, 7, BrainScaleTier::Nano512.default_class_id());
    let before = BiochemistryState::new(&physiology, frame.tick()).unwrap();
    let after = before.advance(Tick(frame.tick().raw() + 1), body, &physiology).unwrap();
    let mut out = basis.outcome().clone();
    out.success = succeeded;
    out.prediction_error = NormalizedScalar::ZERO;
    let work = CognitiveWorkReceipt::zero();
    let out = out
        .with_measured_physiology(MeasuredPhysiologyTransition::new(before, after).unwrap())
        .unwrap()
        .with_v12_joint(joint, work)
        .unwrap();
    let target = PredictionTargetReceipt::for_successor(
        ORGANISM,
        seq,
        selected.action_id,
        frame.tick(),
        frame.frame_digest().0,
        SemanticStateVector::new(vec![0.2, 0.1]).unwrap(),
        JointMotorCondition::from_bundle(&bundle).unwrap(),
        SemanticStateVector::new(vec![0.2, 0.1]).unwrap(),
    )
    .unwrap();
    ExperiencePatch::new_with_decision(
        basis.pre_action().clone(),
        basis.decision().clone(),
        bundle,
        out,
        target,
        work,
        CognitiveContextFrame::empty(ORGANISM, seq, frame.tick()).unwrap(),
    )
    .unwrap()
}

fn scoped_blockage(bank: &MemoryBank, draft: PerceptionFrameDraft) -> (f32, u64, [u64; 4]) {
    let mut recall = bank.recall_frame(&draft).unwrap();
    bank.populate_blockage_support(&mut recall).unwrap();
    let (_, recall) = recall.finalize(draft).unwrap();
    (recall.blockage_support().unwrap()[0], recall.receipt().execution_evidence_work, recall.receipt().bank_digest)
}

#[test]
fn blocked_locomotion_recall_is_target_context_and_outcome_bound() {
    let config = MemoryBankConfig::new(2, 64, 2, 0.72, conf(0.0)).unwrap();
    let target = slot(0, 71, 0.4, [0.0, 0.8, 0.9]);
    let probe = || movement_draft(9, target);
    let mut bank = MemoryBank::new(config).unwrap();
    assert_eq!(scoped_blockage(&bank, probe()).0, 0.0);
    for seq in 1..=3 {
        let patch = sealed_movement(
            &bank,
            seq,
            movement_draft(seq * 2, target),
            MotorChannel::Locomotion,
            PhysicalContactKind::Blocked,
            Vec3f::ZERO,
            false,
        );
        bank.observe_sealed_patch(&patch).unwrap();
        let p = scoped_blockage(&bank, probe()).0;
        assert!(if seq == 1 { p > 0.0 && p <= 0.5 } else { p > 0.5 && p <= 1.0 }, "{p}");
    }
    let expected = scoped_blockage(&bank, probe());
    assert!(expected.1 > 0 && expected.1 <= 2 + MEMORY_FAMILY_SEARCH_CAP as u64 * (1 + MAX_MOTOR_CHANNELS as u64));
    assert!(scoped_blockage(&bank, movement_draft(16_391, target)).0 < expected.0);
    assert_eq!(scoped_blockage(&bank, movement_draft(6, target)).0, 0.0);
    let mut diff_bearing = target;
    diff_bearing.bearing = [1.0, 0.0];
    for changed in [diff_bearing, slot(0, 71, 0.85, [0.0, 0.8, 0.9]), slot(0, 72, 0.4, [0.0, 0.8, 0.9])] {
        assert_eq!(scoped_blockage(&bank, movement_draft(9, changed)).0, 0.0);
    }
    let bytes = serde_json::to_vec(&bank).unwrap();
    let reopened: MemoryBank = serde_json::from_slice(&bytes).unwrap();
    assert_eq!((scoped_blockage(&reopened, probe()), serde_json::to_vec(&reopened).unwrap()), (expected, bytes));
    for (channel, displacement) in
        [(MotorChannel::Orientation, Vec3f::ZERO), (MotorChannel::Locomotion, Vec3f::new(0.1, 0.0, 0.0))]
    {
        let mut isolated = MemoryBank::new(config).unwrap();
        let patch = sealed_movement(
            &isolated,
            1,
            movement_draft(2, target),
            channel,
            PhysicalContactKind::Blocked,
            displacement,
            false,
        );
        isolated.observe_sealed_patch(&patch).unwrap();
        assert_eq!(scoped_blockage(&isolated, probe()).0, 0.0);
    }
    bank.observe_sealed_patch(&sequenced_patch(4, 8, 72, 0.4, 0.8, 0.0)).unwrap();
    let success = sealed_movement(
        &bank,
        5,
        movement_draft(10, target),
        MotorChannel::Locomotion,
        PhysicalContactKind::Moved,
        Vec3f::new(0.1, 0.0, 0.0),
        true,
    );
    assert_eq!(
        MemoryBank::new(config).unwrap().observe_sealed_patch(&success).unwrap().kind,
        MemoryUpdateKind::IgnoredLowInformation
    );
    assert_eq!(
        bank.observe_sealed_patch(&success).unwrap().kind,
        MemoryUpdateKind::Evicted { removed: MemoryId(1), inserted: MemoryId(3) }
    );
    let reopened: MemoryBank = serde_json::from_slice(&serde_json::to_vec(&bank).unwrap()).unwrap();
    assert_eq!(scoped_blockage(&reopened, movement_draft(12, target)).0, 0.0);
}
