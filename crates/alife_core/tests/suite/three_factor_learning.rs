use crate::fx::{
    default_pre_action, early_mammal_phenotype, neural_sel, ns, phys, priv_cand, priv_frame, seal_patch, val,
};
use alife_core::*;

const ORGANISM: OrganismId = OrganismId(7);
const PHENOTYPE: PhenotypeHash = PhenotypeHash([11, 22, 33, 44]);

#[test]
fn replay_preserves_the_named_eight_lane_frame() {
    let lanes = [0.25_f32, 0., -0.5, 0., 0., 0., 0., 0.125];
    let sample = serde_json::json!({"prediction_residual": 0.25, "frame": lanes});
    let frame: NeuromodulatoryFrame = serde_json::from_value(sample).unwrap();
    assert_eq!(frame.lanes(), &lanes);
    assert_eq!(serde_json::to_value(frame).unwrap(), serde_json::json!({"frame": lanes}));
    let invalid = serde_json::json!({"frame": [0, 0, 0, 0, 0, 0, 0, 2]});
    assert!(serde_json::from_value::<NeuromodulatoryFrame>(invalid).is_err());
}

fn sealed_neural_patch(
    seq: ExperienceSequenceId,
    reward: f32,
    pain: f32,
    frustration: f32,
    novelty: f32,
) -> ExperiencePatch {
    let tick = Tick::new(seq.raw());
    let cand = priv_cand(
        0,
        101,
        ActionKind::Move,
        CandidateActionFamily::Approach,
        ActionTarget::new(Some(WorldEntityId(55)), Some(Vec3f::new(1.0, 0.0, 2.0))),
        0.9,
        0.2,
        2,
        4,
    );
    let frame = priv_frame(ORGANISM, tick, Vec3f::ZERO, vec![cand]);
    let pre = default_pre_action(seq, BrainScaleTier::Nano512, PHENOTYPE, 42, 0.35, frame.clone());
    let sel = neural_sel(0, 0.75, 0.8);
    let cmd = frame.candidates()[0].to_command(ORGANISM, sel.confidence).unwrap();
    let decision = DecisionSnapshot::from_neural_selection(seq, PHENOTYPE, 7, 1, &frame, sel, cmd).unwrap();
    let physiology = early_mammal_phenotype(42, 42, 1, BrainClassSpec::for_tier(BrainScaleTier::Nano512).id);
    let before = BiochemistryState::new(&physiology, tick).unwrap();
    let after = before.advance(Tick::new(tick.raw() + 1), BodyEventDelta::zero(), &physiology).unwrap();
    let outcome = PostActionOutcome::new(
        ORGANISM,
        seq,
        Tick::new(tick.raw() + 1),
        reward >= 0.0,
        phys(PhysicalContactKind::Moved, Some(WorldEntityId(55)), Vec3f::new(0.25, 0.0, 0.0), 0.1),
        HomeostaticDelta {
            drives: DriveDelta { hunger: -0.4, fatigue: -0.2, brain_atp: 0.2, ..DriveDelta::zero() },
            hormones: EndocrineDelta::zero(),
        },
        val(reward),
        ns(frustration),
        ns(pain),
        val(0.1),
        ns(novelty),
    )
    .unwrap()
    .with_measured_physiology(MeasuredPhysiologyTransition::new(before, after).unwrap())
    .unwrap();
    seal_patch(seq, pre, decision, outcome).unwrap()
}

#[test]
fn credit_packet_is_derived_exactly_from_matching_sealed_gpu_evidence() {
    let patch = sealed_neural_patch(ExperienceSequenceId(99), 0.25, 0.1, 0.2, 0.3);
    let packet = OutcomeCreditPacket::from_sealed_patch(&patch).unwrap();
    let ev = patch.decision().neural_evidence().unwrap();
    assert_eq!(
        (
            packet.schema_version(),
            packet.organism_id(),
            packet.sequence_id(),
            packet.originating_tick(),
            packet.outcome_tick(),
            packet.phenotype_hash(),
            packet.frame_digest()
        ),
        (
            SchemaVersions::CURRENT.learning.raw(),
            ORGANISM,
            patch.header().sequence_id,
            patch.header().world_tick,
            patch.outcome().outcome_tick,
            ev.phenotype_hash,
            ev.frame_digest
        )
    );
    assert_eq!(
        (
            packet.active_activation_side(),
            packet.selected_candidate(),
            packet.selected_family(),
            packet.selected_action(),
            packet.candidate_feature_digest(),
            packet.dispatch_generation(),
            packet.modulator().prediction_residual()
        ),
        (
            1,
            ev.candidate_index,
            ev.action_family,
            ev.action_id,
            ev.candidate_feature_digest,
            ev.dispatch_generation,
            0.3
        )
    );
    let phys_t = patch.outcome().measured_physiology.unwrap();
    assert_eq!(
        (packet.modulator().pain(), packet.modulator().frustration(), packet.modulator().novelty()),
        (phys_t.pain_delta.raw().max(0.0), 0.2 * phys_t.before.value_profile().disappointment, 0.0)
    );
    assert!((-1.0..=1.0).contains(&packet.modulator().homeostatic_improvement()));
    assert_eq!(
        packet.replay_key(),
        OutcomeCreditReplayKey {
            organism_id: ORGANISM,
            phenotype_hash: PHENOTYPE,
            sequence_id: ExperienceSequenceId(99)
        }
    );
}

#[test]
fn injury_credit_tracks_only_the_change_in_sensed_pain() {
    for (initial_pain, expected_credit) in [(1.0, 0.0), (0.75, 0.25)] {
        let orig = sealed_neural_patch(ExperienceSequenceId(99), 0.0, 0.0, 0.0, 0.0);
        let p = orig.outcome().measured_physiology.unwrap();
        let (mut before, mut after) = (p.before, p.after);
        before.homeostasis.drives.pain = initial_pain;
        after.homeostasis.drives.pain = 1.0;
        after.body.set_health(before.body.health - 0.2).unwrap();
        let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
        assert_eq!(measured.pain_delta.raw(), expected_credit);
        let patch = seal_patch(
            orig.header().sequence_id,
            orig.pre_action().clone(),
            orig.decision().clone(),
            orig.outcome().clone().with_measured_physiology(measured).unwrap(),
        )
        .unwrap();
        let pain = OutcomeCreditPacket::from_sealed_patch(&patch).unwrap().modulator().pain();
        assert_eq!((pain, patch.outcome().pain_delta.raw()), (expected_credit, pain));
    }
}

#[test]
fn sequence_guard_rejects_wrong_ownership_replay_and_stale_tokens_without_mutation() {
    let mut guard = LearningSequenceGuard::new(ORGANISM, PHENOTYPE);
    let pristine = guard.clone();
    let valid = OutcomeCreditReplayKey {
        organism_id: ORGANISM,
        phenotype_hash: PHENOTYPE,
        sequence_id: ExperienceSequenceId(10),
    };
    for bad in [
        OutcomeCreditReplayKey { organism_id: OrganismId(8), ..valid },
        OutcomeCreditReplayKey { phenotype_hash: PhenotypeHash([1, 2, 3, 4]), ..valid },
    ] {
        assert_eq!(guard.validate_next(bad), Err(ContractError::LearningEvidenceMismatch));
        assert_eq!(guard, pristine);
    }
    let (token, stale) = (guard.validate_next(valid).unwrap(), guard.validate_next(valid).unwrap());
    guard.commit_validated(token).unwrap();
    assert_eq!(guard.last_committed(), Some(valid));
    let committed = guard.clone();
    assert_eq!(guard.commit_validated(stale), Err(ContractError::LearningReplayRejected));
    assert_eq!(guard, committed);
    for raw in [9, 10] {
        assert_eq!(
            guard.validate_next(OutcomeCreditReplayKey { sequence_id: ExperienceSequenceId(raw), ..valid }),
            Err(ContractError::LearningReplayRejected)
        );
        assert_eq!(guard, committed);
    }
}

#[test]
fn sequence_guard_policy_rebind_preserves_cursor_and_rejects_replay_and_old_tokens() {
    let last = OutcomeCreditReplayKey {
        organism_id: ORGANISM,
        phenotype_hash: PHENOTYPE,
        sequence_id: ExperienceSequenceId(42),
    };
    let mut guard = LearningSequenceGuard::restore_validated(ORGANISM, PHENOTYPE, Some(last)).unwrap();
    let old_next = OutcomeCreditReplayKey { sequence_id: ExperienceSequenceId(43), ..last };
    let old_token = guard.validate_next(old_next).unwrap();
    let new_hash = PhenotypeHash([7, 11, 13, 17]);
    let original = guard.clone();
    assert!(guard.rebind_phenotype(PhenotypeHash([8; 4]), new_hash).is_err() && guard == original);
    guard.rebind_phenotype(PHENOTYPE, new_hash).unwrap();
    assert_eq!(
        (guard.last_committed().unwrap().sequence_id, guard.last_committed().unwrap().organism_id),
        (last.sequence_id, ORGANISM)
    );
    assert_eq!(
        guard.validate_next(OutcomeCreditReplayKey { phenotype_hash: new_hash, ..last }),
        Err(ContractError::LearningReplayRejected)
    );
    assert_eq!(guard.validate_next(old_next), Err(ContractError::LearningEvidenceMismatch));
    assert_eq!(guard.commit_validated(old_token), Err(ContractError::LearningReplayRejected));
    let next = OutcomeCreditReplayKey { phenotype_hash: new_hash, ..old_next };
    let token = guard.validate_next(next).unwrap();
    guard.commit_validated(token).unwrap();
    assert_eq!(guard.last_committed(), Some(next));
    assert!(LearningSequenceGuard::restore_validated(ORGANISM, new_hash, guard.last_committed()).is_ok());
}
