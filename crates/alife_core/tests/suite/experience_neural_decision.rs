use crate::fx::{conf, default_pre_action, neural_sel, ns, phys, priv_cand, priv_frame, seal_patch, val};
use alife_core::*;

const ORGANISM: OrganismId = OrganismId(7);
const SEQ: ExperienceSequenceId = ExperienceSequenceId(99);
const HASH: PhenotypeHash = PhenotypeHash([11, 22, 33, 44]);

fn seal_with_decision(frame: PerceptionFrame, decision: DecisionSnapshot) -> Result<ExperiencePatch, ContractError> {
    let outcome = PostActionOutcome::new(
        ORGANISM,
        SEQ,
        Tick::new(8),
        true,
        phys(PhysicalContactKind::Moved, Some(WorldEntityId(55)), Vec3f::new(0.25, 0.0, 0.0), 0.1),
        HomeostaticDelta::zero(),
        val(0.25),
        ns(0.0),
        ns(0.0),
        val(-0.1),
        ns(0.2),
    )
    .unwrap();
    seal_patch(SEQ, default_pre_action(SEQ, BrainScaleTier::Nano512, HASH, 42, 0.35, frame), decision, outcome)
}

#[test]
fn sealed_patch_binds_gpu_selection_to_the_perception_frame() {
    let frame = priv_frame(
        ORGANISM,
        Tick::new(7),
        Vec3f::ZERO,
        vec![
            priv_cand(0, 4, ActionKind::Inspect, CandidateActionFamily::Inspect, ActionTarget::NONE, 0.8, 0.1, 1, 1),
            priv_cand(
                1,
                101,
                ActionKind::Move,
                CandidateActionFamily::Approach,
                ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1.0, 0.0, 2.0))),
                0.9,
                0.2,
                2,
                4,
            ),
        ],
    );
    let sel = neural_sel(frame.candidates()[1].candidate_index, 0.75, 0.8);
    let select = |cmd| DecisionSnapshot::from_neural_selection(SEQ, HASH, 7, 1, &frame, sel, cmd);
    let cmd_for = |c: &ActionCandidate| c.to_command(ORGANISM, conf(0.8)).unwrap();
    let decision = select(cmd_for(&frame.candidates()[1])).unwrap();
    let mut value = serde_json::to_value(&decision).unwrap();
    let patch = seal_with_decision(frame.clone(), decision).unwrap();
    let ev = patch.decision().neural_evidence().unwrap();
    assert_eq!(
        (ev.base_digest, ev.frame_digest, ev.action_id, ev.action_family, patch.pre_action().policy_backend()),
        (
            patch.pre_action().base_digest().unwrap(),
            patch.pre_action().frame_digest().unwrap(),
            frame.candidates()[1].action_id,
            CandidateActionFamily::Approach,
            PolicyBackend::NeuralClosedLoopGpu
        )
    );
    value["evidence"]["NeuralClosedLoopGpu"]["phenotype_hash"][0] = serde_json::json!(999u64);
    let tampered: DecisionSnapshot = serde_json::from_value(value).unwrap();
    assert!(select(cmd_for(&frame.candidates()[0])).is_err());
    let c1 = &frame.candidates()[1];
    for (target, dur) in [
        (ActionTarget::new(Some(WorldEntityId(99)), c1.target.position), c1.min_duration),
        (c1.target, DurationTicks::new(3)),
    ] {
        let wrong = ActionCommand::structured(
            ORGANISM,
            c1.action_id,
            c1.kind,
            target,
            Intensity::new(1.0).unwrap(),
            dur,
            conf(0.8),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(select(wrong).is_err());
    }
    assert!(seal_with_decision(frame, tampered).is_err());
}
