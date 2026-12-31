use crate::fx::{conf, default_pre_action, empty_bank, neural_sel, ns, phys, seal_patch, val};
use alife_core::*;

const ORGANISM: OrganismId = OrganismId(7);
const HASH: PhenotypeHash = PhenotypeHash([1, 2, 3, 4]);

fn sensory(tick: Tick, target: WorldEntityId) -> SensorySnapshot {
    let channels = SensoryChannels::try_from_groups(
        [0.0; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT],
        [0.25; SENSORY_AUDITORY_CHANNEL_COUNT],
        [0.1; SENSORY_SMELL_CHANNEL_COUNT],
        [0.2; SENSORY_TACTILE_CHANNEL_COUNT],
        ns(0.05),
        ns(0.7),
        AffordanceBits::NONE,
    )
    .unwrap();
    let mut snap =
        SensorySnapshot::new(ORGANISM, tick, Vec3f::new(1.0, 2.0, 3.0), channels, Default::default()).unwrap();
    let heard = |uid, token_id, pos, c, ch| HeardToken {
        utterance_id: UtteranceId::new(uid).unwrap(),
        sequence_position: 0,
        source_kind: UtteranceSourceKind::Creature,
        speaker_id: Some(OrganismId(8)),
        addressee: None,
        source_entity: Some(target),
        token_id,
        source_position: pos,
        confidence: conf(c),
        teacher_channel: Some(ch),
    };
    snap.context_streams.vocal_tokens[0] =
        Some(heard(target.raw(), 101, Vec3f::new(1.5, 2.0, 3.0), 0.8, TeacherPerceptionChannel::Hearing));
    snap.language_context.heard_tokens[0] =
        Some(heard(target.raw() + 1, 202, Vec3f::new(1.25, 2.0, 3.0), 0.7, TeacherPerceptionChannel::Writing));
    snap.social_context.nearest_agents[0] = Some(SocialAgentSnapshot {
        agent_id: OrganismId(8),
        body_entity: Some(WorldEntityId(70)),
        relative_position: Vec3f::new(0.5, 0.0, 1.0),
        gaze_direction: Vec3f::new(0.0, 0.0, 1.0),
        orientation_forward: Vec3f::new(0.0, 0.0, 1.0),
        affinity: val(0.3),
        proximity: ns(0.75),
    });
    snap.semantic_context = Some(SemanticContextRef {
        feature_flags: ContextFeatureFlags::SEMANTIC_CODES,
        confidence: conf(0.65),
        compressed_codes: vec![CompressedSemanticCode { codebook_id: 1, code: 44, salience: ns(0.6) }],
        salience: vec![SemanticSalienceEntry { concept_id: ConceptCellId(33), salience: ns(0.7) }],
    });
    snap.gaussian_context = Some(GaussianContextRef {
        egocentric_bin_hash: 55,
        feature_flags: ContextFeatureFlags::GAUSSIAN_CLUSTERS,
        confidence: conf(0.75),
        clusters: vec![GaussianSalienceEntry {
            cluster_id: GaussianClusterId(66),
            salience: ns(0.5),
            distance_meters: 2.5,
        }],
    });
    snap.validate_contract().unwrap();
    snap
}

fn patch(
    seq_raw: u64,
    tick_raw: u64,
    target: WorldEntityId,
    success: bool,
    reward: f32,
    err: f32,
    contradiction: bool,
) -> ExperiencePatch {
    let (tick, seq) = (Tick::new(tick_raw), ExperienceSequenceId(seq_raw));
    let slot = GroundedObjectSlotV1 {
        slot_index: 0,
        tracked_object_id: TrackedObjectId(target.raw()),
        bearing: [0.0, 0.5],
        distance: 0.5,
        relative_velocity: [0.0; 3],
        color: [0.2, 0.4, 0.7],
        material: [0.3, 0.5, 0.1],
        shape: [0.6, 0.2, 0.4],
        chemical: [0.0, 0.1, 0.0],
        contact: 0.0,
        proprioception: [0.0; 2],
        temperature: 0.1,
        terrain: [0.2, 0.3],
        confidence: conf(0.9),
    };
    let (ct, features) =
        (ActionTarget::new(Some(target), Some(Vec3f::new(0.0, 0.0, 1.0))), slot.candidate_features().unwrap());
    let cand = |idx, id, kind, family| {
        ActionCandidate::new(
            idx,
            ActionId(id),
            kind,
            family,
            CandidateObservationRef::ObjectSlot(0),
            ct,
            features,
            conf(0.8),
            ns(0.0),
            DurationTicks::new(4),
            DurationTicks::new(4),
        )
        .unwrap()
    };
    let draft = PerceptionFrameDraft::new(
        ORGANISM,
        tick,
        SensorProfile::GroundedObjectSlotsV1,
        sensory(tick, target),
        BodySnapshot {
            pose: Pose { translation: Vec3f::new(1.0, 2.0, 3.0), rotation: Quatf::IDENTITY },
            velocity: Velocity::ZERO,
        },
        HomeostaticSnapshot::baseline(tick),
        vec![
            cand(0, 300, ActionKind::Move, CandidateActionFamily::Approach),
            cand(1, 400, ActionKind::Interact, CandidateActionFamily::Contact),
        ],
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, tick).unwrap(),
        vec![slot],
    )
    .unwrap();
    let (frame, recall) = empty_bank().recall_frame(&draft).unwrap().finalize(draft).unwrap();
    let cmd = frame.candidates()[1].to_command(ORGANISM, conf(0.8)).unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        seq,
        HASH,
        seq.raw(),
        (seq.raw() & 1) as u8,
        &frame,
        neural_sel(1, 0.75, 0.8),
        cmd,
    )
    .unwrap()
    .with_finalized_memory_recall(&frame, &recall, 1)
    .unwrap();
    let pre = default_pre_action(seq, BrainScaleTier::Standard2048, HASH, 42, 0.35, frame);
    let mut out = PostActionOutcome::new(
        ORGANISM,
        seq,
        Tick::new(tick_raw + 1),
        success,
        phys(
            if success { PhysicalContactKind::Touch } else { PhysicalContactKind::Blocked },
            Some(target),
            Vec3f::new(0.0, 0.0, if success { 0.25 } else { 0.0 }),
            0.1,
        ),
        HomeostaticDelta::zero(),
        val(reward),
        ns(if success { 0.05 } else { 0.6 }),
        ns(0.0),
        val(-0.1),
        ns(err),
    )
    .unwrap();
    out.contradiction_observed = contradiction;
    out.teacher_feedback = Some(TeacherFeedbackObservation {
        channel: TeacherPerceptionChannel::Hearing,
        source_entity: Some(WorldEntityId(77)),
        valence: val(reward),
        confidence: conf(0.9),
    });
    out.validate_contract().unwrap();
    seal_patch(seq, pre, decision, out).unwrap()
}

fn map() -> TopologySidecar {
    let profile =
        SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, Tick::ZERO)
            .unwrap()
            .identity();
    TopologySidecar::new_profiled(
        ORGANISM,
        profile,
        TopologicalMapConfig {
            max_concepts: 16,
            max_edges: 32,
            max_simplexes: 16,
            max_unresolved_gaps: 8,
            edge_decay_per_tick: ns(0.1),
        },
    )
    .unwrap()
}

fn observe(map: &mut TopologySidecar, p: &ExperiencePatch) -> TopologyUpdate {
    let r = map.observe_sealed_patch(p);
    assert!(!r.rejected_invalid && !r.replay_rejected);
    r.update.unwrap()
}

#[test]
fn concept_creation_from_sealed_patch_records_grounded_multimodal_bindings() {
    let mut map = map();
    let update = observe(&mut map, &patch(99, 10, WorldEntityId(2), true, 0.25, 0.2, false));
    assert_eq!((update.primary_concept_id, map.concepts().len(), map.simplexes().len()), (ConceptCellId(1), 2, 1));
    let c = map.concept(update.primary_concept_id).unwrap();
    assert!(
        c.bindings.objects.contains(&TrackedObjectId(2))
            && c.bindings.words.contains(&101)
            && c.bindings.words.contains(&202)
    );
    assert!(c.bindings.drives.iter().any(|d| d.channel == DriveChannel::Curiosity));
    assert!(c.bindings.actions.iter().any(|a| a.action_id == ActionId(400) && a.kind == ActionKind::Interact));
    assert_eq!(
        (c.bindings.emotions.observation_count, c.bindings.locations[0], c.bindings.affordances, c.observation_count),
        (1, Vec3f::new(1.0, 2.0, 3.0), AffordanceBits::NONE, 1)
    );
    assert!(
        c.bindings.agents.contains(&OrganismId(8))
            && c.bindings.semantic_refs.contains(&ConceptCellId(33))
            && c.bindings.cluster_refs.contains(&GaussianClusterId(66))
    );
}

#[test]
fn v11_active_concepts_and_gaps_change_context_and_reconcile() {
    let mut sidecar = map();
    let act = |s: &TopologySidecar, id| {
        s.context_contribution().unwrap().active_concepts.iter().find(|e| e.concept_id == id).unwrap().activation.raw()
    };
    let first = observe(&mut sidecar, &patch(99, 10, WorldEntityId(2), true, 0.25, 0.2, false));
    let first_act = act(&sidecar, first.primary_concept_id);
    let primary = observe(&mut sidecar, &patch(100, 20, WorldEntityId(2), true, 0.25, 0.2, false)).primary_concept_id;
    let baseline = sidecar.context_contribution().unwrap();
    assert!(act(&sidecar, primary) > first_act && sidecar.split_concept(primary, Tick::new(30), ns(0.8)).is_err());
    let mut frame = CognitiveContextFrame::empty(ORGANISM, ExperienceSequenceId(100), Tick::new(20)).unwrap();
    let empty_digest = frame.canonical_digest().unwrap();
    frame.apply_topology_context(&baseline).unwrap();
    assert_ne!(frame.canonical_digest().unwrap(), empty_digest);

    let mismatch = observe(&mut sidecar, &patch(101, 30, WorldEntityId(2), false, -0.6, 0.9, false));
    let (gap_id, action_concept) = (mismatch.gap_ids[0], sidecar.edge(mismatch.edge_ids[0]).unwrap().to);
    let gap = sidecar.gap(gap_id).unwrap();
    assert!(
        gap.source_concepts.len() == 2
            && gap.source_concepts.contains(&primary)
            && gap.source_concepts.contains(&action_concept)
    );
    let voltage = gap.curiosity_voltage.raw();
    assert_eq!(observe(&mut sidecar, &patch(102, 35, WorldEntityId(2), false, -0.6, 0.9, false)).gap_ids, vec![gap_id]);
    assert!(sidecar.counts().unresolved_gaps == 1 && sidecar.gap(gap_id).unwrap().curiosity_voltage.raw() >= voltage);
    let with_gap = sidecar.context_contribution().unwrap();
    assert!(!with_gap.active_gaps.is_empty() && with_gap.gap_voltage.raw() > 0.0);
    frame.apply_topology_context(&with_gap).unwrap();
    assert!(!frame.gap.active_gaps.is_empty());

    let split = sidecar.split_concept(primary, Tick::new(36), ns(0.8)).unwrap();
    assert!(split != primary && sidecar.counts().concepts == 3);
    assert!(sidecar.context_contribution().unwrap().active_concepts.iter().any(|e| e.concept_id == split));
    let src_objs = sidecar.map().concept(primary).unwrap().bindings.objects.clone();
    assert!(
        !src_objs.is_empty()
            && sidecar.map().concept(split).unwrap().bindings.objects.iter().all(|o| src_objs.contains(o))
    );
    assert!(sidecar.map().concept(primary).unwrap().bindings.semantic_refs.contains(&split));
    assert!(sidecar
        .map()
        .edges()
        .iter()
        .any(|e| e.from == primary && e.to == split && e.relation == EdgeRelationKind::Contradicts));
    assert!(sidecar.merge_concepts(primary, split, Tick::new(37)).is_err());

    observe(&mut sidecar, &patch(103, 40, WorldEntityId(2), true, 0.25, 0.05, false));
    let g1 = sidecar.gap(gap_id).unwrap();
    assert!(
        g1.status == GapResolutionStatus::BiasingCuriosity
            && g1.curiosity_voltage.raw() < voltage
            && !sidecar.context_contribution().unwrap().active_gaps.is_empty()
    );
    observe(&mut sidecar, &patch(104, 50, WorldEntityId(2), true, 0.25, 0.05, false));
    assert!(
        sidecar.gap(gap_id).unwrap().status == GapResolutionStatus::Resolved
            && sidecar.context_contribution().unwrap().active_gaps.is_empty()
    );
    observe(&mut sidecar, &patch(105, 60, WorldEntityId(2), true, 0.25, 0.05, false));
    assert!(sidecar.map().concept(primary).unwrap().bindings.emotions.mean_prediction_error.raw() <= 0.35);
    let before_decay = act(&sidecar, primary);
    sidecar.decay_active_state(4).unwrap();
    assert!(act(&sidecar, primary) < before_decay);
    sidecar.merge_concepts(primary, split, Tick::new(61)).unwrap();
    assert!(
        sidecar.counts().concepts == 2
            && sidecar.map().edges().iter().all(|e| e.from != e.to)
            && sidecar.map().concepts().iter().all(|c| !c.bindings.semantic_refs.contains(&split))
    );
}
