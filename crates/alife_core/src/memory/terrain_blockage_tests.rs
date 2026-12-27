//! Sealed V12 contract fixtures. They exercise the two real game retrieval
//! paths without assuming which candidate a neural selector would choose.
use crate::experience::ChannelPhysicalOutcome;
use crate::*;

const OWNER: OrganismId = OrganismId(81);
const ENABLED: bool = cfg!(all(
    feature = "terrain-blockage-recall",
    feature = "lab-gpu-tests",
    feature = "lab-world-epoch",
    not(feature = "game-frontend")
));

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
    Noisy,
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
        View::Noisy => channels.auditory_acoustic.fill(1.0),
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
    MildBlock,
    NeutralBlock,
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
    let seq = ExperienceSequenceId(time + 80);
    let ctx = CognitiveContextFrame::empty(OWNER, seq, draft.tick()).unwrap();
    let mut prepared = memory.recall_frame(&draft).unwrap().with_cognitive_context(ctx).unwrap();
    memory.bank().populate_blockage_support(&mut prepared).unwrap();
    let (frame, recall) = prepared.finalize_validated(draft).unwrap();
    seal(frame, &recall, event, false)
}

fn seal(frame: PerceptionFrame, recall: &FinalizedMemoryRecall, event: Event, live: bool) -> ExperiencePatch {
    let ctx = recall.cognitive_context().unwrap().clone();
    let time = frame.tick().raw();
    let seq = ctx.sequence_id;
    let index = match event {
        Event::NoOp => 0,
        Event::Turn => 2,
        Event::Targeted => 3,
        _ => 1,
    };
    let candidate = frame.candidates()[index];
    let confidence = Confidence::new(if event == Event::MildBlock { 0.25 } else { 1.0 }).unwrap();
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
    .with_finalized_memory_recall(&frame, recall, candidate.candidate_index)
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
    let mut after = before.advance(next, body, &physiology).unwrap();
    // Control with the exact same effort and contact but no valued consequence.
    if event == Event::NeutralBlock {
        after.homeostasis =
            HomeostaticSnapshot::new(next, before.homeostasis.drives, before.homeostasis.hormones).unwrap();
    }
    let disappointment = match event {
        Event::MildBlock => 0.4,
        Event::NeutralBlock => 0.0,
        _ if succeeded => 0.0,
        _ => 0.8,
    };
    let work = CognitiveWorkReceipt::zero();
    let outcome = PostActionOutcome::new(
        OWNER,
        seq,
        next,
        succeeded,
        physical,
        HomeostaticDelta { drives: DriveDelta::zero(), hormones: EndocrineDelta::zero() },
        SignedValence::ZERO,
        NormalizedScalar::new(disappointment).unwrap(),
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
    let pre =
        PreActionSnapshot::from_neural_frame(seq, spec.id, hash, genome.id, genome.schema_version, development, frame)
            .unwrap();
    if live {
        let mut outcome = outcome;
        outcome.contradiction_observed = !succeeded;
        // A surprising success is meaningful enough to retain independently
        // from a failed forward step in the same scalar context.
        if event == Event::Moved {
            outcome.prediction_error = NormalizedScalar::new(0.25).unwrap();
        }
        let digest = recall.cognitive_context_digest().unwrap();
        ExperiencePatch::new_v12_with_decision_validated(
            pre,
            decision,
            bundle,
            outcome,
            prediction,
            work,
            ctx,
            Some(digest),
        )
        .unwrap()
    } else {
        ExperiencePatch::new_v12_with_decision(pre, decision, bundle, outcome, prediction, work, ctx).unwrap()
    }
}

fn observe(memory: &mut MemorySidecarState, time: u64, event: Event) {
    let p = patch(memory, time, event, View::Same);
    memory.observe_sealed_patch(&p).unwrap();
}

#[derive(Debug, PartialEq)]
struct Projection {
    frame: PerceptionFrame,
    recall: FinalizedMemoryRecall,
    changed: Vec<usize>,
    extra_work: u64,
}

fn project(
    bank: &MemoryBank,
    draft: PerceptionFrameDraft,
    prepared: PreparedMemoryRecall,
    sequence: u64,
) -> Projection {
    let ctx = CognitiveContextFrame::empty(draft.organism_id(), ExperienceSequenceId(sequence), draft.tick()).unwrap();
    let mut prepared = prepared.with_validated_cognitive_context_runtime(ctx).unwrap();
    // Use the same evidence, scalar recall and exact same draft throughout.
    let (ordinary_frame, ordinary) = prepared.clone().finalize_validated(draft.clone()).unwrap();
    let (support, work) = super::executed_action::blockage_support(&bank.candidate_store, &prepared.candidate_queries);
    bank.populate_blockage_support(&mut prepared).unwrap();
    assert!(bank.populate_blockage_support(&mut prepared).is_err());
    let checked = prepared.clone().finalize(draft.clone()).unwrap();
    let (frame, recall) = prepared.finalize_validated(draft).unwrap();
    recall.validate_for_frame(&frame).unwrap();
    assert_eq!((&checked.0, &checked.1), (&frame, &recall));
    assert_eq!(recall.blockage_support().unwrap(), support);
    assert_eq!(support[..3], [0.0; 3]);
    assert_eq!(ordinary.cognitive_context_digest().unwrap(), recall.cognitive_context_digest().unwrap());
    assert_eq!(ordinary.executed_actions(), recall.executed_actions());
    assert_eq!(ordinary.receipt().bank_digest, recall.receipt().bank_digest);
    assert_eq!(ordinary.receipt().candidates, recall.receipt().candidates);
    assert_eq!(ordinary.receipt().similarity_evaluations, recall.receipt().similarity_evaluations);
    let extra_work = recall.receipt().execution_evidence_work - ordinary.receipt().execution_evidence_work - work;
    let old = &ordinary.context().candidates;
    let new = &recall.context().candidates;
    for i in [0, 2, 3] {
        assert_eq!(old[i], new[i]);
    }
    let (a, b) = (old[1], new[1]);
    assert_eq!(a.target_latent, b.target_latent);
    assert_eq!(a.target_confidence, b.target_confidence);
    assert_eq!(a.target_source_count, b.target_source_count);
    assert_eq!(a.best_target_source, b.best_target_source);
    let changed: Vec<_> = (0..4)
        .filter(|&i| a.family_value[i] * a.family_confidence.raw() != b.family_value[i] * b.family_confidence.raw())
        .map(|i| 32 + i)
        .collect();
    assert!(changed.is_empty() || ENABLED, "disabled recall modified a family input");
    if changed.is_empty() {
        assert_eq!(ordinary_frame, frame);
        assert_eq!(ordinary.candidate_keys(), recall.candidate_keys());
        assert_eq!(a, b);
    } else {
        assert!(extra_work > 0);
        assert_eq!(ordinary_frame.base_digest(), frame.base_digest());
        assert_ne!(ordinary_frame.frame_digest(), frame.frame_digest());
        assert_ne!(ordinary_frame.context().canonical_digest(), frame.context().canonical_digest());
        assert_eq!(b.family_source_count, 1);
        assert!(b.best_family_source.is_some());
    }
    if !ENABLED {
        assert_eq!(extra_work, 0);
    }
    assert_eq!(recall.context().to_perception_context_block().unwrap().values(), frame.context().values());
    assert_eq!(recall.receipt().context_digest, frame.context().canonical_digest());
    for key in recall.candidate_keys() {
        assert_eq!(key.retrieval_context_digest(), frame.context().canonical_digest());
        assert_eq!(key.final_frame_digest(), frame.frame_digest());
    }
    #[cfg(all(
        feature = "terrain-blockage-recall",
        feature = "lab-gpu-tests",
        feature = "lab-world-epoch",
        not(feature = "game-frontend")
    ))]
    {
        let probe = recall.terrain_recall_probe();
        assert_eq!(probe, checked.1.terrain_recall_probe());
        assert_eq!(probe["changed_weighted_input_lanes"], serde_json::json!(changed));
        assert_eq!(probe["input_changed"], !changed.is_empty());
        assert_eq!(probe["terrain_work"], extra_work);
        assert_eq!(probe["execution_evidence_work"], recall.receipt().execution_evidence_work);
        assert_eq!(probe["candidate_index"], 1);
        assert_eq!(probe["context_candidate"], serde_json::json!(&frame.context().values()[16..32]));
        assert_eq!(probe["eligible"], probe["reason"].is_null());
    }
    Projection { frame, recall, changed, extra_work }
}

fn probe(memory: &MemorySidecarState, time: u64, view: View) -> Projection {
    let d = draft(OWNER, time, view);
    let prepared = memory.recall_frame(&d).unwrap();
    project(memory.bank(), d, prepared, time + 80)
}

fn expect_inactive(result: &Projection) {
    assert!(result.changed.is_empty());
    #[cfg(all(
        feature = "terrain-blockage-recall",
        feature = "lab-gpu-tests",
        feature = "lab-world-epoch",
        not(feature = "game-frontend")
    ))]
    assert_eq!(result.recall.terrain_recall_probe()["eligible"], false);
}

fn cold(bank: &MemoryBank) -> MemoryBank {
    let bytes = serde_json::to_vec(bank).unwrap();
    let restored: MemoryBank = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), bytes);
    restored
}

#[test]
fn latest_sealed_prediction_changes_only_the_forward_neural_inputs() {
    let mut m = memory();
    expect_inactive(&probe(&m, 10, View::Same));
    observe(&mut m, 10, Event::MildBlock);
    let latest = patch(&m, 11, Event::Blocked, View::Same);
    let fresh = super::candidate_recall::candidate_record_from_patch(MemoryId(1), &latest).unwrap();
    assert!(fresh.family_value[0] < 0.0);
    assert_eq!(fresh.family_value[1], 0.0);
    assert!(fresh.family_value[2] > 0.0);
    let receipt = m.observe_sealed_patch(&latest).unwrap();
    let MemoryUpdateKind::Merged { into } = receipt.kind else { panic!("expected one mixed-confidence episode") };
    let before = m.export_active_bank().unwrap();
    let result = probe(&m, 12, View::Same);
    let ordinary = cold(m.bank());
    let d = draft(OWNER, 12, View::Same);
    let control = project(&ordinary, d.clone(), ordinary.recall_frame(&d).unwrap(), 92);
    expect_inactive(&control);
    assert_eq!(result.recall.blockage_support(), control.recall.blockage_support());
    assert_eq!(result.recall.blockage_support().unwrap(), [0.; 4]);
    assert_eq!(result.recall.receipt().bank_digest, control.recall.receipt().bank_digest);
    if ENABLED {
        assert!(result.changed.contains(&32) && result.changed.contains(&34));
        assert!(!result.changed.contains(&33));
        let row = result.recall.context().candidates[1];
        assert_eq!(row.family_value, fresh.family_value);
        assert_eq!(row.best_family_source, Some(into));
        let q = result.recall.candidate_keys()[1].query();
        let similarity = super::candidate_recall::family_similarity(q.features(), &fresh.query_features);
        let confidence = fresh.confidence * super::candidate_recall::retention_factor(&fresh, q.tick()) * similarity;
        assert_eq!(row.family_confidence.raw(), confidence.clamp(0.0, 1.0));
        assert_eq!(result.extra_work, 6 + 2 * result.frame.context().values().len() as u64);
    } else {
        assert_eq!(result, control);
    }
    #[cfg(all(
        feature = "terrain-blockage-recall",
        feature = "lab-gpu-tests",
        feature = "lab-world-epoch",
        not(feature = "game-frontend")
    ))]
    {
        let probe = result.recall.terrain_recall_probe();
        assert_eq!(probe["eligible"], true);
        assert_eq!(probe["retained_sequence"], 91);
        assert_eq!(probe["cue_match"], true);
    }
    assert_eq!(result, probe(&m, 12, View::Same));
    let next = patch(&m, 12, Event::Blocked, View::Same);
    assert_eq!(next.pre_action().perception(), &result.frame);
    let bytes = serde_json::to_vec(&next).unwrap();
    let restored: ExperiencePatch = serde_json::from_slice(&bytes).unwrap();
    restored.validate_contract().unwrap();
    assert_eq!(restored, next);
    assert_eq!(m.export_active_bank().unwrap(), before);
}

#[test]
fn an_already_exact_prediction_needs_no_change_or_reencoding() {
    let mut m = memory();
    observe(&mut m, 10, Event::Blocked);
    let result = probe(&m, 11, View::Same);
    assert!(result.recall.context().candidates[1].family_value[0] < 0.0);
    assert!(result.changed.is_empty());
    assert_eq!(result.extra_work, if ENABLED { 6 } else { 0 });
    #[cfg(all(
        feature = "terrain-blockage-recall",
        feature = "lab-gpu-tests",
        feature = "lab-world-epoch",
        not(feature = "game-frontend")
    ))]
    assert_eq!(result.recall.terrain_recall_probe()["eligible"], true);
}

#[test]
fn same_mean_and_max_are_insufficient_and_clocks_must_be_adjacent() {
    let mut m = memory();
    observe(&mut m, 9, Event::MildBlock);
    observe(&mut m, 10, Event::Blocked);
    for view in [View::Reversed, View::Turned, View::Moving, View::OffGround, View::Carrying, View::Dark, View::Touch] {
        expect_inactive(&probe(&m, 11, view));
    }
    for time in [9, 10, 12, 99] {
        expect_inactive(&probe(&m, time, View::Same));
    }
    for (owner, seq) in [(OWNER, 90), (OWNER, 92), (OrganismId(82), 91)] {
        let d = draft(owner, 11, View::Same);
        let recall = m.bank().recall_frame(&d).unwrap();
        expect_inactive(&project(m.bank(), d, recall, seq));
    }
    let d = draft(OWNER, 11, View::Same);
    let mut unbound = m.recall_frame(&d).unwrap();
    let before = unbound.context().clone();
    m.bank().populate_blockage_support(&mut unbound).unwrap();
    assert_eq!(unbound.finalize(d).unwrap().1.context(), &before);
    let p = patch(&m, 11, Event::Blocked, View::Reversed);
    m.observe_sealed_patch(&p).unwrap();
    expect_inactive(&probe(&m, 12, View::Same));
    assert_eq!(!probe(&m, 12, View::Reversed).changed.is_empty(), ENABLED);
}

#[test]
fn joint_turn_travel_neutral_outcome_and_external_blocks_break_the_match() {
    let mut m = memory();
    observe(&mut m, 10, Event::MildBlock);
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
        Event::NeutralBlock,
    ] {
        let mut branch = m.clone();
        let p = patch(&branch, 11, event, View::Same);
        if event == Event::NeutralBlock {
            assert_eq!(p.outcome().experienced_valence(), SignedValence::ZERO);
        }
        branch.observe_sealed_patch(&p).unwrap();
        expect_inactive(&probe(&branch, 12, View::Same));
        expect_inactive(&probe(&branch, 11, View::Same));
    }
    for view in [View::Moving, View::OffGround, View::Carrying, View::Dark] {
        let mut branch = m.clone();
        let p = patch(&branch, 11, Event::Blocked, view);
        branch.observe_sealed_patch(&p).unwrap();
        expect_inactive(&probe(&branch, 12, View::Same));
    }
}

#[test]
fn tracked_suppression_and_factual_readout_are_identical_at_fixed_evidence() {
    let mut m = memory();
    observe(&mut m, 9, Event::Targeted);
    observe(&mut m, 10, Event::MildBlock);
    observe(&mut m, 11, Event::Blocked);
    let d = draft(OWNER, 12, View::Same);
    let ordinary = cold(m.bank());
    let control = project(&ordinary, d.clone(), ordinary.recall_frame_with_execution_evidence(&d).unwrap(), 92);
    let prepared = m.recall_frame_with_execution_evidence(&d).unwrap();
    let result = project(m.bank(), d, prepared, 92);
    assert!(result.recall.executed_actions()[1].is_none());
    assert!(result.recall.executed_actions()[3].is_some());
    assert_eq!(result.recall.executed_actions(), control.recall.executed_actions());
    assert_eq!(result.recall.blockage_support(), control.recall.blockage_support());
    assert!(result.recall.blockage_support().unwrap()[3] > 0.0);
    assert_eq!(!result.changed.is_empty(), ENABLED);
}

#[test]
fn neither_cache_hits_nor_refreshes_export_the_fresh_row() {
    let mut m = memory();
    let initial = draft(OWNER, 10, View::Same);
    let cache = m.recall_frame_runtime(&initial, &Default::default(), true).unwrap().1.unwrap();
    observe(&mut m, 10, Event::MildBlock);
    let p = patch(&m, 11, Event::Blocked, View::Same);
    m.observe_sealed_patch_runtime(&p).unwrap();
    let ordinary = cold(m.bank());
    let d = draft(OWNER, 12, View::Same);
    for refresh in [false, true] {
        let (prepared, update) = m.recall_frame_runtime(&d, &cache, refresh).unwrap();
        let (plain, plain_update) = ordinary.recall_frame_runtime(&d, &cache, refresh).unwrap();
        assert_eq!(update, plain_update);
        assert_eq!(prepared.context(), plain.context());
        assert_eq!(update.is_some(), refresh);
        if !refresh {
            assert_eq!(prepared.receipt().similarity_evaluations, 0);
        }
        let result = project(m.bank(), d.clone(), prepared, 92);
        let control = project(&ordinary, d.clone(), plain, 92);
        assert_eq!(result.recall.blockage_support(), control.recall.blockage_support());
        assert_eq!(!result.changed.is_empty(), ENABLED);
        if ENABLED {
            assert_eq!(result.recall.context().candidates[1], probe(&m, 12, View::Same).recall.context().candidates[1]);
        }
        let cache = update.as_ref().unwrap_or(&cache);
        for (time, view) in [(12, View::Reversed), (12, View::Moving), (13, View::Same)] {
            let d = draft(OWNER, time, view);
            let (hit, next) = m.recall_frame_runtime(&d, cache, false).unwrap();
            assert!(next.is_none());
            assert_eq!(hit.receipt().similarity_evaluations, 0);
            let projected = project(m.bank(), d.clone(), hit, time + 80);
            expect_inactive(&projected);
            let (cold_hit, _) = ordinary.recall_frame_runtime(&d, cache, false).unwrap();
            assert_eq!(projected.frame, project(&ordinary, d, cold_hit, time + 80).frame);
        }
    }
}

mod retention {
    use super::*;
    use crate::memory::candidate_recall::{
        candidate_record_from_patch, corroborated_retrieval, merge_candidate_records,
    };

    fn paired(
        m: &MemorySidecarState,
        d: PerceptionFrameDraft,
        prepared: PreparedMemoryRecall,
        event: Event,
    ) -> (ExperiencePatch, ExperiencePatch) {
        let seq = d.tick().raw() + 80;
        let ctx = CognitiveContextFrame::empty(OWNER, ExperienceSequenceId(seq), d.tick()).unwrap();
        let (plain_frame, plain_recall) =
            prepared.clone().with_cognitive_context(ctx).unwrap().finalize(d.clone()).unwrap();
        let projected = project(m.bank(), d.clone(), prepared, seq);
        assert_eq!(!projected.changed.is_empty(), ENABLED);
        assert_eq!(
            finalized_memory_attention_evidence(&plain_recall).unwrap(),
            finalized_memory_attention_evidence(&projected.recall).unwrap()
        );
        // Reconstruct the actual neural frame as an outcome copy may do.
        let copied = d.finalize(projected.recall.context().to_perception_context_block().unwrap()).unwrap();
        assert_eq!(copied, projected.frame);
        let plain = seal(plain_frame, &plain_recall, event, true);
        let exposed = seal(copied, &projected.recall, event, true);
        assert_eq!(plain.outcome(), exposed.outcome());
        assert_eq!(plain.selected_bundle(), exposed.selected_bundle());
        assert_eq!(
            plain.pre_action().perception().frame_digest() != exposed.pre_action().perception().frame_digest(),
            ENABLED
        );
        (plain, exposed)
    }

    fn check_merge(m: &MemorySidecarState, plain: &ExperiencePatch, exposed: &ExperiencePatch, agrees: bool) {
        let measured = candidate_record_from_patch(MemoryId(7), exposed).unwrap();
        assert_eq!(measured, candidate_record_from_patch(MemoryId(7), plain).unwrap());
        // The old test used the neural row. Force disagreement in both
        // directions, then check actual salience and full portable bytes.
        let row = &exposed.pre_action().perception().context().values()[16..32];
        let neural_agrees = row[15] > 0.0
            && row[13] > 0.0
            && row[8..12].iter().zip(measured.family_value).all(|(x, y)| (*x - y).abs() <= 0.2);
        assert_eq!(neural_agrees != agrees, ENABLED);
        assert_eq!(corroborated_retrieval(plain, &measured).unwrap(), agrees);
        assert_eq!(corroborated_retrieval(exposed, &measured).unwrap(), agrees);

        let mut control = m.clone();
        let mut experiment = m.clone();
        let receipt = control.observe_sealed_patch_runtime(plain).unwrap();
        let MemoryUpdateKind::Merged { into } = receipt.kind else { panic!("expected a real merge") };
        let old = &m.bank().candidate_store.records[&into.raw()];
        let unrefreshed = merge_candidate_records(old, &measured).unwrap().salience_q16;
        let refreshed = old.salience_q16.max(measured.salience_q16).saturating_add(u16::MAX / 16);
        assert_ne!(unrefreshed, refreshed);
        let expected = if agrees { refreshed } else { unrefreshed };
        // Re-seal cloned parts on the checked path as well as using the
        // original fast seal. An Arc clone alone would miss a lost binding.
        let copy = ExperiencePatch::new_v12_with_decision(
            exposed.pre_action().clone(),
            exposed.decision().clone(),
            exposed.selected_bundle().unwrap().clone(),
            exposed.outcome().clone(),
            exposed.prediction_target().unwrap().clone(),
            *exposed.cognitive_work().unwrap(),
            exposed.pre_action().cognitive_context.clone().unwrap(),
        )
        .unwrap();
        assert_eq!(&copy, exposed);
        let (actual, undo) = experiment.observe_sealed_patch_with_undo(&copy, true).unwrap();
        assert_eq!(actual, receipt);
        assert_eq!(experiment.bank().candidate_store.records[&into.raw()].salience_q16, expected);
        assert_eq!(experiment.export_active_bank().unwrap(), control.export_active_bank().unwrap());
        experiment.restore_observation_undo(undo);
        assert_eq!(experiment.export_active_bank().unwrap(), m.export_active_bank().unwrap());
        experiment.observe_sealed_patch(exposed).unwrap();
        assert_eq!(experiment.export_active_bank().unwrap(), control.export_active_bank().unwrap());
    }

    fn quiet_success_then_noisy_block(first: Event) -> (MemorySidecarState, RuntimeMemoryRecallCache) {
        let mut m = memory();
        observe(&mut m, 9, first);
        let success = probe(&m, 10, View::Same);
        let moved = seal(success.frame, &success.recall, Event::Moved, true);
        assert!(matches!(m.observe_sealed_patch(&moved).unwrap().kind, MemoryUpdateKind::Inserted { .. }));
        // Sound changes scalar similarity while the grounded visual cue
        // remains identical. The quiet retrieval favors the latest quiet
        // success. The neural projection instead exposes the noisy block.
        let noisy = draft(OWNER, 11, View::Noisy);
        let (prepared, cache) = m.recall_frame_runtime(&noisy, &Default::default(), true).unwrap();
        let a = project(m.bank(), noisy, prepared, 91);
        let blocked = seal(a.frame, &a.recall, Event::Blocked, true);
        assert!(matches!(m.observe_sealed_patch(&blocked).unwrap().kind, MemoryUpdateKind::Inserted { .. }));
        (m, cache.unwrap())
    }

    #[test]
    fn neural_recall_can_neither_award_nor_remove_a_salience_refresh() {
        let (m, cache) = quiet_success_then_noisy_block(Event::Blocked);
        let d = draft(OWNER, 12, View::Same);
        let refreshed = m.recall_frame_runtime(&d, &cache, true).unwrap().0;
        let (hit, update) = m.recall_frame_runtime(&d, &cache, false).unwrap();
        assert!(update.is_none());
        for prepared in [m.recall_frame(&d).unwrap(), refreshed, hit] {
            assert_eq!(prepared.context().candidates[1].family_value[1], 1.0);
            for (event, agrees) in [(Event::Blocked, false), (Event::Moved, true)] {
                let (plain, exposed) = paired(&m, d.clone(), prepared.clone(), event);
                check_merge(&m, &plain, &exposed, agrees);
            }
        }
    }

    #[test]
    fn empty_cache_hit_stays_empty_for_retention_and_checkpoint_replay() {
        let mut m = memory();
        let d = draft(OWNER, 10, View::Same);
        let cache = m.recall_frame_runtime(&d, &Default::default(), true).unwrap().1.unwrap();
        observe(&mut m, 10, Event::Blocked);
        let d = draft(OWNER, 11, View::Same);
        let (hit, update) = m.recall_frame_runtime(&d, &cache, false).unwrap();
        assert!(update.is_none());
        assert_eq!(hit.context().candidates[1].family_source_count, 0);
        let (plain, exposed) = paired(&m, d, hit, Event::Blocked);
        check_merge(&m, &plain, &exposed, false);

        let json = serde_json::to_string(&exposed).unwrap();
        assert!(!json.contains("terrain_retention"));
        let replay: ExperiencePatch = serde_json::from_str(&json).unwrap();
        assert_eq!(replay, exposed);
        assert_eq!(replay.causal_digest().unwrap(), exposed.causal_digest().unwrap());
        let before = m.export_active_bank().unwrap();
        if ENABLED {
            // The same sealed bytes can follow *opposite* ordinary results.
            // No standalone wire reader can infer a first-time bonus here.
            let full = probe(&m, 11, View::Same);
            let fresh = seal(full.frame, &full.recall, Event::Blocked, true);
            assert_eq!(serde_json::to_string(&fresh).unwrap(), json);
            let measured = candidate_record_from_patch(MemoryId(7), &fresh).unwrap();
            assert!(corroborated_retrieval(&fresh, &measured).unwrap());
            assert_eq!(m.observe_sealed_patch(&replay).unwrap_err(), ScaffoldContractError::MissingPhaseData);
        } else {
            assert!(m.clone().observe_sealed_patch(&replay).is_ok());
        }
        assert_eq!(m.export_active_bank().unwrap(), before);
        m.observe_sealed_patch(&exposed).unwrap();
        let active = m.export_active_bank().unwrap();
        let mut restored =
            MemorySidecarState::restore_portable(m.profile(), *m.compaction_checkpoint(), active.clone(), None)
                .unwrap();
        assert_eq!(restored.observe_sealed_patch(&replay).unwrap_err(), ScaffoldContractError::MemoryReplayRejected);
        assert_eq!(restored.export_active_bank().unwrap(), active);
    }

    #[test]
    fn unrelated_selected_candidate_keeps_its_own_evidence_even_on_wire_copy() {
        let (m, _) = quiet_success_then_noisy_block(Event::Targeted);
        let d = draft(OWNER, 12, View::Same);
        let prepared = m.recall_frame(&d).unwrap();
        assert_eq!(prepared.context().candidates[1].family_value[1], 1.0);
        assert_eq!(prepared.context().candidates[3].family_value[1], 0.0);
        let (plain, exposed) = paired(&m, d, prepared, Event::Targeted);
        let measured = candidate_record_from_patch(MemoryId(7), &plain).unwrap();
        assert!(corroborated_retrieval(&plain, &measured).unwrap());
        let replay: ExperiencePatch = serde_json::from_slice(&serde_json::to_vec(&exposed).unwrap()).unwrap();
        let mut control = m.clone();
        let receipt = control.observe_sealed_patch(&plain).unwrap();
        assert!(matches!(receipt.kind, MemoryUpdateKind::Merged { .. }));
        for p in [exposed, replay] {
            let mut copy = m.clone();
            assert_eq!(copy.observe_sealed_patch(&p).unwrap(), receipt);
            assert_eq!(copy.export_active_bank().unwrap(), control.export_active_bank().unwrap());
        }
    }
}

#[test]
fn replay_invalidation_and_undo_preserve_the_original_seal() {
    let mut m = memory();
    observe(&mut m, 9, Event::MildBlock);
    let p = patch(&m, 10, Event::Blocked, View::Same);
    m.observe_sealed_patch(&p).unwrap();
    let first = probe(&m, 11, View::Same);
    assert_eq!(m.observe_sealed_patch(&p).unwrap_err(), ScaffoldContractError::MemoryReplayRejected);
    assert_eq!(probe(&m, 11, View::Same), first);
    let before = m.export_active_bank().unwrap();
    let d = draft(OWNER, 11, View::Same);
    let stale = m.recall_frame(&d).unwrap();
    let branch = m.clone();
    let p = patch(&m, 11, Event::Moved, View::Same);
    let (_, undo) = m.observe_sealed_patch_with_undo(&p, true).unwrap();
    expect_inactive(&project(m.bank(), d, stale, 91));
    assert_eq!(probe(&branch, 11, View::Same), first);
    m.restore_observation_undo(undo);
    assert_eq!(m.export_active_bank().unwrap(), before);
    assert_eq!(probe(&m, 11, View::Same), first);
}

#[test]
fn compaction_and_founder_rebinding_cannot_reuse_a_live_match() {
    let mut m = memory();
    observe(&mut m, 9, Event::MildBlock);
    observe(&mut m, 10, Event::Blocked);
    let owner = OrganismId(82);
    let founder = m.durable_founder_clone(owner).unwrap();
    let d = draft(owner, 11, View::Same);
    expect_inactive(&project(founder.bank(), d.clone(), founder.recall_frame(&d).unwrap(), 91));
    let d = draft(OWNER, 11, View::Same);
    let stale = m.recall_frame(&d).unwrap();
    let compact = m.prepare_compaction(1, 4, 1).unwrap();
    m.commit_compaction(compact).unwrap();
    expect_inactive(&project(m.bank(), d, stale, 91));
    expect_inactive(&probe(&m, 11, View::Same));
}

#[test]
fn unchanged_portable_bank_needs_one_fresh_seal_after_restore() {
    let mut m = memory();
    observe(&mut m, 10, Event::MildBlock);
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
    expect_inactive(&probe(&restored, 12, View::Same));
    let raw = cold(m.bank());
    let d = draft(OWNER, 12, View::Same);
    expect_inactive(&project(&raw, d.clone(), raw.recall_frame(&d).unwrap(), 92));
    observe(&mut restored, 12, Event::Blocked);
    assert_eq!(!probe(&restored, 13, View::Same).changed.is_empty(), ENABLED);
}

// Check the real certified compiler output by decoder metadata. Do not
// assume a flat weight offset or infer a preferred action from a sign.
#[cfg(all(
    feature = "terrain-blockage-recall",
    feature = "lab-gpu-tests",
    feature = "lab-world-epoch",
    not(feature = "game-frontend")
))]
#[test]
fn certified_r86_has_trained_approach_family_inputs() {
    let inputs: PhenotypeCompilerInputs =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/compiler-inputs.json"))
            .unwrap();
    let trained = inputs.n2048_candidate_asset().unwrap();
    let brain = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
    let plan = brain.candidate_decoder().memory_channel().unwrap();
    assert_eq!(plan.family_value_lane_start(), 32);
    assert_eq!(plan.max_candidate_gain(), 0.5);
    let mut nonzero = [0_u32; 4];
    let mut sums = [0.0_f64; 4];
    for (id, synapse) in brain.synapses().iter().enumerate() {
        let CompiledSynapseKind::Decoder(coordinate) = synapse.kind() else { continue };
        if coordinate.head() != DecoderHeadKind::MemoryContext || coordinate.family() != CandidateActionFamily::Approach
        {
            continue;
        }
        let lane = u32::from(coordinate.input_lane());
        if lane < plan.family_value_lane_start() {
            continue;
        }
        let index = (lane - plan.family_value_lane_start()) as usize;
        let w = synapse.genetic_weight();
        assert_eq!(w.to_bits(), trained.weights()[id].to_bits());
        if w != 0.0 {
            nonzero[index] += 1;
        }
        sums[index] += f64::from(w);
    }
    assert_eq!(nonzero, [40; 4]);
    // Valence has negative effective genetic gain and danger has positive
    // gain. A true negative experience need not discourage the forward step.
    for (sum, observed) in sums.into_iter().zip([-20.961877, 35.282837, 20.982214, -22.569504]) {
        assert!((sum - observed).abs() < 1e-5, "{sum}");
    }
}
