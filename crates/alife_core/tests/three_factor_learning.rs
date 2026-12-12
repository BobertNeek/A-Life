use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, BiochemistryState, BodyEventDelta,
    BodySnapshot, BrainClassSpec, BrainGenome, BrainScaleTier, CandidateActionFamily,
    CandidateFeatureVector, CandidateObservationRef, Confidence, CreatureGenome, DecisionSnapshot,
    DevelopmentState, DriveDelta, DurationTicks, EndocrineDelta, ExperiencePatch,
    ExperiencePatchBuilder, ExperienceSequenceId, FoundationGeneticIdentity, HomeostaticDelta,
    HomeostaticSnapshot, LearningSequenceGuard, LobeKind, MeasuredPhysiologyTransition,
    NeuralActionSelection, NormalizedScalar, OrganismId, OutcomeCreditPacket,
    OutcomeCreditReplayKey, PerceptionFrame, PhenotypeHash, PhysicalActionOutcome,
    PhysicalContactKind, PostActionOutcome, ScaffoldContractError, SchemaVersions, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, SignedValence,
    Tick, Vec3f, Velocity, WorldEntityId,
};

const ORGANISM: OrganismId = OrganismId(7);
const PHENOTYPE: PhenotypeHash = PhenotypeHash([11, 22, 33, 44]);

fn sequence(raw: u64) -> ExperienceSequenceId {
    ExperienceSequenceId(raw)
}

fn perception(organism_id: OrganismId, tick: Tick) -> PerceptionFrame {
    let sensory = SensorySnapshot::new(
        organism_id,
        tick,
        Vec3f::ZERO,
        SensoryChannels::ZERO,
        Default::default(),
    )
    .unwrap();
    let candidate = ActionCandidate::new(
        0,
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
    .unwrap();
    PerceptionFrame::new(
        organism_id,
        tick,
        SensorProfile::PrivilegedAffordanceV1,
        sensory,
        BodySnapshot {
            pose: alife_core::Pose::IDENTITY,
            velocity: Velocity::ZERO,
        },
        HomeostaticSnapshot::baseline(tick),
        vec![candidate],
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

#[allow(clippy::too_many_arguments)]
fn sealed_neural_patch(
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    sequence_id: ExperienceSequenceId,
    reward: f32,
    pain: f32,
    frustration: f32,
    novelty: f32,
) -> ExperiencePatch {
    let tick = Tick::new(sequence_id.raw());
    let frame = perception(organism_id, tick);
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let genome = BrainGenome::scaffold(42, spec.id);
    let development = DevelopmentState::new(genome.id, tick, NormalizedScalar::new(0.35).unwrap())
        .with_enabled_lobes([
            LobeKind::PerceptualIntegration,
            LobeKind::TemporalPredictive,
            LobeKind::ActionPlanning,
        ]);
    let pre_action = alife_core::PreActionSnapshot::from_neural_frame(
        sequence_id,
        spec.id,
        phenotype_hash,
        genome.id,
        genome.schema_version,
        development,
        frame.clone(),
    )
    .unwrap();
    let selection = NeuralActionSelection {
        candidate_index: 0,
        logit: 0.75,
        confidence: Confidence::new(0.8).unwrap(),
        active_tiles: 12,
        active_synapses: 144,
    };
    let command = frame.candidates()[0]
        .to_command(organism_id, selection.confidence)
        .unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        sequence_id,
        phenotype_hash,
        7,
        1,
        &frame,
        selection,
        command,
    )
    .unwrap();
    let physiology = CreatureGenome::early_mammal_founder(
        42,
        FoundationGeneticIdentity::new(42, 1, 1, spec.id).unwrap(),
    )
    .unwrap()
    .express()
    .unwrap();
    let before = BiochemistryState::new(&physiology, tick).unwrap();
    let after = before
        .advance(
            Tick::new(tick.raw() + 1),
            BodyEventDelta::zero(),
            &physiology,
        )
        .unwrap();
    let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
    let outcome = PostActionOutcome::new(
        organism_id,
        sequence_id,
        Tick::new(tick.raw() + 1),
        reward >= 0.0,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Moved,
            target_entity: Some(WorldEntityId(55)),
            displacement: Vec3f::new(0.25, 0.0, 0.0),
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.1).unwrap(),
        },
        HomeostaticDelta {
            drives: DriveDelta {
                hunger: -0.4,
                fatigue: -0.2,
                brain_atp: 0.2,
                ..DriveDelta::zero()
            },
            hormones: EndocrineDelta::zero(),
        },
        SignedValence::new(reward).unwrap(),
        NormalizedScalar::new(frustration).unwrap(),
        NormalizedScalar::new(pain).unwrap(),
        SignedValence::new(0.1).unwrap(),
        NormalizedScalar::new(novelty).unwrap(),
    )
    .unwrap()
    .with_measured_physiology(measured)
    .unwrap();

    ExperiencePatchBuilder::new(sequence_id)
        .record_pre_action(pre_action)
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(outcome)
        .unwrap()
        .seal()
        .unwrap()
}

#[test]
fn credit_packet_is_derived_exactly_from_matching_sealed_gpu_evidence() {
    let patch = sealed_neural_patch(ORGANISM, PHENOTYPE, sequence(99), 0.25, 0.1, 0.2, 0.3);
    let packet = OutcomeCreditPacket::from_sealed_patch(&patch).unwrap();
    let evidence = patch.decision().neural_evidence().unwrap();

    assert_eq!(
        packet.schema_version(),
        SchemaVersions::CURRENT.learning.raw()
    );
    assert_eq!(packet.organism_id(), ORGANISM);
    assert_eq!(packet.sequence_id(), patch.header().sequence_id);
    assert_eq!(packet.originating_tick(), patch.header().world_tick);
    assert_eq!(packet.outcome_tick(), patch.outcome().outcome_tick);
    assert_eq!(packet.phenotype_hash(), evidence.phenotype_hash);
    assert_eq!(packet.frame_digest(), evidence.frame_digest);
    assert_eq!(packet.active_activation_side(), 1);
    assert_eq!(packet.selected_candidate(), evidence.candidate_index);
    assert_eq!(packet.selected_family(), evidence.action_family);
    assert_eq!(packet.selected_action(), evidence.action_id);
    assert_eq!(
        packet.candidate_feature_digest(),
        evidence.candidate_feature_digest
    );
    assert_eq!(packet.dispatch_generation(), evidence.dispatch_generation);
    assert_eq!(packet.modulator().prediction_residual(), 0.3);
    let physiology = patch.outcome().measured_physiology.unwrap();
    assert_eq!(
        packet.modulator().pain(),
        physiology.pain_delta.raw().max(0.0)
    );
    assert_eq!(
        packet.modulator().frustration(),
        0.2 * physiology.before.value_profile().disappointment
    );
    assert_eq!(packet.modulator().novelty(), 0.0);
    assert!((-1.0..=1.0).contains(&packet.modulator().homeostatic_improvement()));
    assert_eq!(
        packet.replay_key(),
        OutcomeCreditReplayKey {
            organism_id: ORGANISM,
            phenotype_hash: PHENOTYPE,
            sequence_id: sequence(99),
        }
    );
}

#[test]
fn injury_credit_tracks_only_the_change_in_sensed_pain() {
    for (initial_pain, expected_credit) in [(1.0, 0.0), (0.75, 0.25)] {
        let original = sealed_neural_patch(ORGANISM, PHENOTYPE, sequence(99), 0.0, 0.0, 0.0, 0.0);
        let physiology = original.outcome().measured_physiology.unwrap();
        let mut before = physiology.before;
        before.homeostasis.drives.pain = initial_pain;
        let mut after = physiology.after;
        after.homeostasis.drives.pain = 1.0;
        after.body.set_health(before.body.health - 0.2).unwrap();
        let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
        assert_eq!(measured.pain_delta.raw(), expected_credit);
        let patch = ExperiencePatchBuilder::new(original.header().sequence_id)
            .record_pre_action(original.pre_action().clone())
            .unwrap()
            .record_decision(original.decision().clone())
            .unwrap()
            .record_outcome(
                original
                    .outcome()
                    .clone()
                    .with_measured_physiology(measured)
                    .unwrap(),
            )
            .unwrap()
            .seal()
            .unwrap();
        let pain = OutcomeCreditPacket::from_sealed_patch(&patch)
            .unwrap()
            .modulator()
            .pain();
        assert_eq!(pain, expected_credit);
        assert_eq!(
            patch.outcome().pain_delta.raw(),
            pain,
            "memory and learning must receive the same perceived pain change"
        );
    }
}

#[test]
fn sequence_guard_rejects_wrong_ownership_replay_and_stale_tokens_without_mutation() {
    let mut guard = LearningSequenceGuard::new(ORGANISM, PHENOTYPE);
    let pristine = guard.clone();
    let valid = OutcomeCreditReplayKey {
        organism_id: ORGANISM,
        phenotype_hash: PHENOTYPE,
        sequence_id: sequence(10),
    };
    let wrong_organism = OutcomeCreditReplayKey {
        organism_id: OrganismId(8),
        ..valid
    };
    let wrong_phenotype = OutcomeCreditReplayKey {
        phenotype_hash: PhenotypeHash([1, 2, 3, 4]),
        ..valid
    };
    assert_eq!(
        guard.validate_next(wrong_organism),
        Err(ScaffoldContractError::LearningEvidenceMismatch)
    );
    assert_eq!(guard, pristine);
    assert_eq!(
        guard.validate_next(wrong_phenotype),
        Err(ScaffoldContractError::LearningEvidenceMismatch)
    );
    assert_eq!(guard, pristine);

    let token = guard.validate_next(valid).unwrap();
    let stale = guard.validate_next(valid).unwrap();
    guard.commit_validated(token).unwrap();
    assert_eq!(guard.last_committed(), Some(valid));
    let committed = guard.clone();
    assert_eq!(
        guard.commit_validated(stale),
        Err(ScaffoldContractError::LearningReplayRejected)
    );
    assert_eq!(guard, committed);

    for raw in [9, 10] {
        let replay = OutcomeCreditReplayKey {
            sequence_id: sequence(raw),
            ..valid
        };
        assert_eq!(
            guard.validate_next(replay),
            Err(ScaffoldContractError::LearningReplayRejected)
        );
        assert_eq!(guard, committed);
    }
}

#[test]
fn sequence_guard_policy_rebind_preserves_cursor_and_rejects_replay_and_old_tokens() {
    let last = OutcomeCreditReplayKey {
        organism_id: ORGANISM,
        phenotype_hash: PHENOTYPE,
        sequence_id: sequence(42),
    };
    let mut guard =
        LearningSequenceGuard::restore_validated(ORGANISM, PHENOTYPE, Some(last)).unwrap();
    let old_next = OutcomeCreditReplayKey {
        sequence_id: sequence(43),
        ..last
    };
    let old_token = guard.validate_next(old_next).unwrap();
    let new_hash = PhenotypeHash([7, 11, 13, 17]);
    let original = guard.clone();
    assert!(guard
        .rebind_phenotype(PhenotypeHash([8; 4]), new_hash)
        .is_err());
    assert_eq!(guard, original);
    guard.rebind_phenotype(PHENOTYPE, new_hash).unwrap();
    assert_eq!(
        guard.last_committed().unwrap().sequence_id,
        last.sequence_id
    );
    assert_eq!(guard.last_committed().unwrap().organism_id, ORGANISM);
    assert_eq!(
        guard.validate_next(OutcomeCreditReplayKey {
            phenotype_hash: new_hash,
            ..last
        }),
        Err(ScaffoldContractError::LearningReplayRejected)
    );
    assert_eq!(
        guard.validate_next(old_next),
        Err(ScaffoldContractError::LearningEvidenceMismatch)
    );
    assert_eq!(
        guard.commit_validated(old_token),
        Err(ScaffoldContractError::LearningReplayRejected)
    );
    let next = OutcomeCreditReplayKey {
        phenotype_hash: new_hash,
        ..old_next
    };
    let token = guard.validate_next(next).unwrap();
    guard.commit_validated(token).unwrap();
    assert_eq!(guard.last_committed(), Some(next));
    assert!(
        LearningSequenceGuard::restore_validated(ORGANISM, new_hash, guard.last_committed())
            .is_ok()
    );
}
