//! Sealed V12 contract fixtures. They exercise the two real game retrieval
//! paths without assuming which candidate a neural selector would choose.
use crate::experience::ChannelPhysicalOutcome;
use crate::*;

const OWNER: OrganismId = OrganismId(81);
const ENABLED: bool = cfg!(all(feature = "terrain-blockage-recall", not(feature = "game-frontend")));

#[derive(Clone, Copy)]
enum View {
    Same,
    Reversed,
    Turned,
    Moving,
    OffGround,
    Carrying,
    Dark,
    Touch,
}

fn draft(owner: OrganismId, time: u64, view: View) -> PerceptionFrameDraft {
    let tick = Tick(time);
    let profile = SensorProfile::GroundedTerrainVisionV1;
    let mut channels = SensoryChannels::ZERO;
    channels.tactile_contact[1] = 1.0;
    channels.visual_affordance.fill(0.5);
    channels.visual_affordance[2] = 0.125;
    let mut body = BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO };
    match view {
        View::Same => {}
        View::Reversed => channels.visual_affordance.reverse(), // Same query mean and maximum.
        View::Turned => body.pose.rotation = Quatf::new(0.0, 1.0, 0.0, 0.0),
        View::Moving => body.velocity.linear.x = 0.01,
        View::OffGround => channels.tactile_contact[1] = 0.0,
        View::Carrying => channels.tactile_contact[2] = 1.0,
        View::Dark => channels.visual_affordance.fill(0.0),
        View::Touch => channels.tactile_contact[0] = 1.0,
    }
    let slot = GroundedObjectSlotV1 {
        slot_index: 0,
        tracked_object_id: TrackedObjectId(71),
        bearing: [1.0, 0.0],
        distance: 0.4,
        relative_velocity: [0.0; 3],
        color: [0.2; 3],
        material: [0.2; 3],
        shape: [0.2; 3],
        chemical: [0.0; 3],
        contact: 0.0,
        proprioception: [0.0; 2],
        temperature: 0.0,
        terrain: [0.0; 2],
        confidence: Confidence::new(1.0).unwrap(),
    };
    let candidates = [103, 105, 604, 101]
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let mut features = CandidateFeatureVector::zero();
            let (kind, family) = if id == 604 {
                features.0[0] = 1.0;
                features.0[19] = 1.0;
                (ActionKind::Look, CandidateActionFamily::Inspect)
            } else {
                if id == 105 {
                    features.0[1] = 1.0;
                    features.0[19] = 1.0;
                }
                (ActionKind::Move, CandidateActionFamily::Approach)
            };
            let (observation, target, features) = if id == 101 {
                (
                    CandidateObservationRef::ObjectSlot(0),
                    ActionTarget::new(Some(WorldEntityId(9000)), Some(Vec3f::new(0.4, 0., 0.))),
                    slot.candidate_features().unwrap(),
                )
            } else {
                (CandidateObservationRef::None, ActionTarget::NONE, features.with_intrinsic_action_basis(kind))
            };
            ActionCandidate::new(
                i as u16,
                ActionId(id),
                kind,
                family,
                observation,
                target,
                features,
                Confidence::new(1.0).unwrap(),
                NormalizedScalar::new(0.1).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap()
        })
        .collect();
    PerceptionFrameDraft::new(
        owner,
        tick,
        profile,
        SensorySnapshot::new(owner, tick, Vec3f::ZERO, channels, Default::default()).unwrap(),
        body,
        HomeostaticSnapshot::new(tick, DriveSnapshot::baseline(), EndocrineSnapshot::baseline()).unwrap(),
        candidates,
        SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick).unwrap(),
        vec![slot],
    )
    .unwrap()
}

fn memory() -> MemorySidecarState {
    MemorySidecarState::new_profiled(
        OWNER,
        draft(OWNER, 1, View::Same).profile_provenance().identity(),
        MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Event {
    Blocked,
    Moved,
    Displaced,
    Succeeded,
    NoOp,
    Turn,
    SimultaneousTurn,
    Held,
    MissingReceipt,
    EntityObstacle,
    Targeted,
}

fn patch(memory: &MemorySidecarState, time: u64, event: Event, view: View) -> ExperiencePatch {
    let draft = draft(OWNER, time, view);
    let (frame, recall) = memory.recall_frame(&draft).unwrap().finalize(draft).unwrap();
    let seq = ExperienceSequenceId(time + 80);
    let index = match event {
        Event::NoOp => 0,
        Event::Turn => 2,
        Event::Targeted => 3,
        _ => 1,
    };
    let candidate = frame.candidates()[index];
    let confidence = Confidence::new(1.0).unwrap();
    let action = candidate.to_command(OWNER, confidence).unwrap();
    let hash = PhenotypeHash([1, 2, 3, 4]);
    let decision = DecisionSnapshot::from_neural_selection(
        seq,
        hash,
        time,
        0,
        &frame,
        NeuralActionSelection {
            candidate_index: candidate.candidate_index,
            logit: 0.7,
            confidence,
            active_tiles: 8,
            active_synapses: 64,
        },
        action,
    )
    .unwrap()
    .with_finalized_memory_recall(&frame, &recall, candidate.candidate_index)
    .unwrap();
    let channel = if event == Event::Turn { MotorChannel::Orientation } else { MotorChannel::Locomotion };
    let mut commands = vec![channel_command_for_action(channel, &action).unwrap()];
    let succeeded = matches!(event, Event::Moved | Event::NoOp | Event::Turn | Event::Succeeded);
    let physical = PhysicalActionOutcome {
        contact: match event {
            Event::Moved => PhysicalContactKind::Moved,
            Event::NoOp | Event::Turn => PhysicalContactKind::None,
            _ => PhysicalContactKind::Blocked,
        },
        target_entity: (event == Event::EntityObstacle).then_some(WorldEntityId(9001)),
        displacement: if matches!(event, Event::Moved | Event::Displaced) {
            Vec3f::new(0.1, 0., 0.)
        } else {
            Vec3f::ZERO
        },
        collision_normal: None,
        energy_cost: NormalizedScalar::new(if matches!(event, Event::Held | Event::NoOp) { 0.0 } else { 0.04 })
            .unwrap(),
    };
    let body = BodyEventDelta { energy: -physical.energy_cost.raw() * 0.375, ..BodyEventDelta::zero() };
    let mut receipt = ChannelPhysicalOutcome::new(channel, physical).unwrap();
    if event != Event::MissingReceipt {
        receipt = receipt
            .with_execution_evidence(
                ExecutedChannelEvidenceV1::new(action.action_id, action.target_entity, succeeded, body).unwrap(),
            )
            .unwrap();
    }
    let mut receipts = vec![receipt];
    if event == Event::SimultaneousTurn {
        let turn = frame.candidates()[2].to_command(OWNER, confidence).unwrap();
        commands.push(channel_command_for_action(MotorChannel::Orientation, &turn).unwrap());
        let rotation = PhysicalActionOutcome { contact: PhysicalContactKind::None, ..physical };
        receipts.push(
            ChannelPhysicalOutcome::new(MotorChannel::Orientation, rotation)
                .unwrap()
                .with_execution_evidence(
                    ExecutedChannelEvidenceV1::new(turn.action_id, None, true, BodyEventDelta::zero()).unwrap(),
                )
                .unwrap(),
        );
    }
    let bundle = MotorCommandBundle::new(OWNER, seq, frame.tick(), commands).unwrap();
    let joint = JointPhysicalOutcome::new(physical, Vec::new()).unwrap().with_channel_outcomes(receipts).unwrap();
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Standard2048);
    let genome = BrainGenome::scaffold(321, spec.id);
    let development = DevelopmentState::new(genome.id, frame.tick(), NormalizedScalar::new(0.5).unwrap())
        .with_enabled_lobes([LobeKind::PerceptualIntegration, LobeKind::TemporalPredictive, LobeKind::ActionPlanning]);
    let physiology =
        CreatureGenome::early_mammal_founder(321, FoundationGeneticIdentity::new(10, 1, 7, spec.id).unwrap())
            .unwrap()
            .express()
            .unwrap();
    let before = BiochemistryState::new(&physiology, frame.tick()).unwrap();
    let next = Tick(time + 1);
    let after = before.advance(next, body, &physiology).unwrap();
    let work = CognitiveWorkReceipt::zero();
    let outcome = PostActionOutcome::new(
        OWNER,
        seq,
        next,
        succeeded,
        physical,
        HomeostaticDelta { drives: DriveDelta::zero(), hormones: EndocrineDelta::zero() },
        SignedValence::ZERO,
        NormalizedScalar::ZERO,
        NormalizedScalar::ZERO,
        SignedValence::ZERO,
        NormalizedScalar::ZERO,
    )
    .unwrap()
    .with_measured_physiology(MeasuredPhysiologyTransition::new(before, after).unwrap())
    .unwrap()
    .with_v12_joint(joint, work)
    .unwrap();
    let state = SemanticStateVector::new(vec![0.2, 0.1]).unwrap();
    let prediction = PredictionTargetReceipt::for_successor(
        OWNER,
        seq,
        action.action_id,
        frame.tick(),
        frame.frame_digest().0,
        state.clone(),
        JointMotorCondition::from_bundle(&bundle).unwrap(),
        state,
    )
    .unwrap();
    let ctx = CognitiveContextFrame::empty(OWNER, seq, frame.tick()).unwrap();
    let pre =
        PreActionSnapshot::from_neural_frame(seq, spec.id, hash, genome.id, genome.schema_version, development, frame)
            .unwrap();
    ExperiencePatch::new_v12_with_decision(pre, decision, bundle, outcome, prediction, work, ctx).unwrap()
}

fn project(
    bank: &MemoryBank,
    draft: PerceptionFrameDraft,
    prepared: PreparedMemoryRecall,
    sequence: u64,
) -> (Vec<f32>, u64) {
    let ctx = CognitiveContextFrame::empty(draft.organism_id(), ExperienceSequenceId(sequence), draft.tick()).unwrap();
    let mut prepared = prepared.with_validated_cognitive_context_runtime(ctx).unwrap();
    let (plain, keys) = prepared.clone().finalize_validated(draft.clone()).unwrap();
    bank.populate_blockage_support(&mut prepared).unwrap();
    assert!(bank.populate_blockage_support(&mut prepared).is_err());
    let (frame, recall) = prepared.finalize_validated(draft).unwrap();
    recall.validate_for_frame(&frame).unwrap();
    assert_eq!(frame, plain);
    assert_eq!(recall.candidate_keys(), keys.candidate_keys());
    assert_eq!(recall.receipt().bank_digest, keys.receipt().bank_digest);
    (recall.blockage_support().unwrap().to_vec(), recall.receipt().execution_evidence_work)
}

fn probe(memory: &MemorySidecarState, time: u64, view: View) -> (Vec<f32>, u64) {
    let d = draft(OWNER, time, view);
    let prepared = memory.recall_frame(&d).unwrap();
    project(memory.bank(), d, prepared, time + 80)
}

fn observe(memory: &mut MemorySidecarState, time: u64, event: Event) {
    let p = patch(memory, time, event, View::Same);
    memory.observe_sealed_patch(&p).unwrap();
}

#[test]
fn repeated_stationary_failures_only_fill_the_forward_row_and_saturate() {
    let mut m = memory();
    assert_eq!(probe(&m, 10, View::Same), (vec![0.0; 4], 0));
    for time in 10..16 {
        observe(&mut m, time, Event::Blocked);
        let before = m.export_active_bank().unwrap();
        let (rows, work) = probe(&m, time + 1, View::Same);
        let count = (time - 9).min(4) as f32;
        let expected = if ENABLED { count / (count + 1.0) } else { 0.0 };
        assert!((rows[1] - expected).abs() < 1.0e-6, "{rows:?}");
        assert_eq!([rows[0], rows[2], rows[3]], [0.; 3]);
        assert_eq!(work, if ENABLED { 4 } else { 0 });
        assert_eq!(probe(&m, time + 1, View::Same), (rows, work));
        assert_eq!(m.export_active_bank().unwrap(), before);
    }
}

#[test]
fn same_mean_and_max_are_insufficient_and_clocks_must_be_adjacent() {
    let mut m = memory();
    observe(&mut m, 10, Event::Blocked);
    for view in [View::Reversed, View::Turned, View::Moving, View::OffGround, View::Carrying, View::Dark, View::Touch] {
        assert_eq!(probe(&m, 11, view).0, [0.; 4]);
    }
    for time in [9, 10, 12, 99] {
        assert_eq!(probe(&m, time, View::Same).0, [0.; 4]);
    }
    for (owner, seq) in [(OWNER, 90), (OWNER, 92), (OrganismId(82), 91)] {
        let d = draft(owner, 11, View::Same);
        let recall = m.bank().recall_frame(&d).unwrap();
        assert_eq!(project(m.bank(), d, recall, seq).0, [0.; 4]);
    }
    let d = draft(OWNER, 11, View::Same);
    let mut unbound = m.recall_frame(&d).unwrap();
    m.bank().populate_blockage_support(&mut unbound).unwrap();
    assert_eq!(unbound.finalize(d).unwrap().1.blockage_support().unwrap(), [0.; 4]);
    let p = patch(&m, 11, Event::Blocked, View::Reversed);
    m.observe_sealed_patch(&p).unwrap();
    assert_eq!(probe(&m, 12, View::Same).0, [0.; 4]);
    assert!((probe(&m, 12, View::Reversed).0[1] - if ENABLED { 0.5 } else { 0.0 }).abs() < 1.0e-6);
}

#[test]
fn travel_turns_non_attempts_and_external_blocks_break_the_chain() {
    let mut m = memory();
    observe(&mut m, 10, Event::Blocked);
    let first = probe(&m, 11, View::Same).0;
    for event in [
        Event::Moved,
        Event::Displaced,
        Event::Succeeded,
        Event::NoOp,
        Event::Turn,
        Event::SimultaneousTurn,
        Event::Held,
        Event::MissingReceipt,
        Event::EntityObstacle,
    ] {
        let mut branch = m.clone();
        observe(&mut branch, 11, event);
        assert_eq!(probe(&branch, 12, View::Same).0, [0.; 4], "{event:?}");
        assert_eq!(probe(&branch, 11, View::Same).0, [0.; 4], "{event:?}");
        observe(&mut branch, 12, Event::Blocked);
        assert_eq!(probe(&branch, 13, View::Same).0, first, "{event:?}");
    }
}

#[test]
fn unavailable_source_cues_and_rejected_replays_cannot_supply_new_evidence() {
    for view in [View::Moving, View::OffGround, View::Carrying, View::Dark] {
        let mut m = memory();
        let p = patch(&m, 10, Event::Blocked, view);
        m.observe_sealed_patch(&p).unwrap();
        assert_eq!(probe(&m, 11, View::Same).0, [0.; 4]);
    }
    let mut m = memory();
    let p = patch(&m, 10, Event::Blocked, View::Same);
    m.observe_sealed_patch(&p).unwrap();
    let first = probe(&m, 11, View::Same);
    assert_eq!(m.observe_sealed_patch(&p).unwrap_err(), ScaffoldContractError::MemoryReplayRejected);
    assert_eq!(probe(&m, 11, View::Same), first);
    let d = draft(OWNER, 11, View::Same);
    let stale = m.recall_frame(&d).unwrap();
    observe(&mut m, 11, Event::Blocked);
    assert_eq!(project(m.bank(), d, stale, 91).0, [0.; 4]);
}

#[test]
fn tracked_approach_support_remains_distinct_and_recall_is_read_only() {
    let mut m = memory();
    observe(&mut m, 10, Event::Targeted);
    let targeted = probe(&m, 11, View::Same).0;
    assert_eq!(targeted[..3], [0.; 3]);
    assert!(targeted[3] > 0.);
    observe(&mut m, 11, Event::Blocked);
    let rows = probe(&m, 12, View::Same).0;
    assert!(rows[3] > 0.);
    assert_eq!(rows[1] > 0., ENABLED);
    let d = draft(OWNER, 12, View::Same);
    let plain = m.recall_frame_with_execution_evidence(&d).unwrap();
    assert!(plain.executed_actions()[1].is_none());
    assert!(plain.executed_actions()[3].is_some());
    assert!(plain.finalize(d).unwrap().1.blockage_support().is_none());
}

#[test]
fn cached_and_refreshed_recall_use_current_cues_and_undo_is_exact() {
    let mut m = memory();
    let initial = draft(OWNER, 10, View::Same);
    let cache = m.recall_frame_runtime(&initial, &Default::default(), true).unwrap().1.unwrap();
    let p = patch(&m, 10, Event::Blocked, View::Same);
    m.observe_sealed_patch_runtime(&p).unwrap();
    let first = probe(&m, 11, View::Same);
    for refresh in [false, true] {
        for view in [View::Same, View::Reversed, View::Moving] {
            let d = draft(OWNER, 11, view);
            let (prepared, update) = m.recall_frame_runtime(&d, &cache, refresh).unwrap();
            assert_eq!(update.is_some(), refresh);
            if !refresh {
                assert_eq!(prepared.receipt().similarity_evaluations, 0);
            }
            assert_eq!(project(m.bank(), d, prepared, 91), probe(&m, 11, view));
        }
    }
    let before = m.export_active_bank().unwrap();
    let p = patch(&m, 11, Event::Moved, View::Same);
    let (_, undo) = m.observe_sealed_patch_with_undo(&p, true).unwrap();
    assert_eq!(probe(&m, 11, View::Same).0, [0.; 4]);
    m.restore_observation_undo(undo);
    assert_eq!(m.export_active_bank().unwrap(), before);
    assert_eq!(probe(&m, 11, View::Same), first);
}

#[test]
fn unchanged_portable_bank_needs_one_fresh_seal_after_restore() {
    let mut m = memory();
    observe(&mut m, 10, Event::Blocked);
    let first = probe(&m, 11, View::Same);
    observe(&mut m, 11, Event::Blocked);
    let bytes = serde_json::to_vec(&m.export_active_bank().unwrap()).unwrap();
    let mut restored = MemorySidecarState::restore_portable(
        m.profile(),
        *m.compaction_checkpoint(),
        serde_json::from_slice(&bytes).unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(serde_json::to_vec(&restored.export_active_bank().unwrap()).unwrap(), bytes);
    assert_eq!(probe(&restored, 12, View::Same), (vec![0.; 4], 0));
    let raw_bank = serde_json::to_vec(m.bank()).unwrap();
    let cold: MemoryBank = serde_json::from_slice(&raw_bank).unwrap();
    assert_eq!(serde_json::to_vec(&cold).unwrap(), raw_bank);
    let d = draft(OWNER, 12, View::Same);
    let recall = cold.recall_frame(&d).unwrap();
    assert_eq!(project(&cold, d, recall, 92), (vec![0.; 4], 0));
    observe(&mut restored, 12, Event::Blocked);
    assert_eq!(probe(&restored, 13, View::Same), first);
}
