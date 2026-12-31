use alife_core::{
    ActionKind, CandidateObservationRef, HomeostaticSnapshot, OrganismId, PerceptionContextBlock,
    ScaffoldContractError, SensorProfile, Tick, Vec3f, MAX_ACTION_CANDIDATES,
};
use alife_world::{
    enumerate_privileged_candidates, HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld,
    CANDIDATE_FEATURE_BEARING_COS_LANE, CANDIDATE_FEATURE_BEARING_SIN_LANE, CANDIDATE_FEATURE_DISTANCE_LANE,
    HEADLESS_VISION_RADIUS,
};

const ORGANISM: OrganismId = OrganismId(17);

fn pos(x: f32, y: f32) -> Vec3f {
    Vec3f::new(x, y, 0.0)
}

fn frame_world() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(41)
        .agent("agent", ORGANISM, pos(0.0, 0.0))
        .food("object", pos(1.0, 0.0), 0.7)
        .build()
        .unwrap()
}

fn perception_frame(world: &mut HeadlessWorld, tick: Tick, profile: SensorProfile) -> alife_core::PerceptionFrame {
    world.perception_frame(ORGANISM, tick, profile, HomeostaticSnapshot::baseline(tick)).unwrap()
}

#[test]
fn perception_and_candidates_share_one_authoritative_tick_and_empty_context() {
    let mut world = frame_world();
    let tick = Tick::new(3);
    let homeostasis = HomeostaticSnapshot::baseline(tick);
    let report = world.sensory_report(ORGANISM, tick).unwrap();
    let enumerated = enumerate_privileged_candidates(&report, SensorProfile::PrivilegedAffordanceV1).unwrap();
    let draft =
        world.perception_frame_draft(ORGANISM, tick, SensorProfile::PrivilegedAffordanceV1, homeostasis).unwrap();
    let frame = world.perception_frame(ORGANISM, tick, SensorProfile::PrivilegedAffordanceV1, homeostasis).unwrap();
    assert_eq!(draft.tick(), tick);
    assert_eq!(draft.body().pose.translation, report.core_snapshot.observer_position);
    assert_eq!(draft.sensory().tick, tick);
    assert_eq!(draft.sensory(), &report.core_snapshot);
    assert_eq!(draft.homeostasis().tick, tick);
    assert_eq!(frame.tick(), frame.sensory().tick);
    assert_eq!(frame.tick(), frame.homeostasis().tick);
    assert_eq!(draft.base_digest(), frame.base_digest());
    assert_eq!(draft.candidates(), enumerated);
    assert_eq!(draft.candidates(), frame.candidates());
    let visible = &report.visible_entities[0];
    for candidate in &draft.candidates()[3..8] {
        assert_eq!(candidate.target.entity, Some(visible.id));
        assert_eq!(candidate.observation, CandidateObservationRef::None);
        assert!(candidate.features.0[CANDIDATE_FEATURE_BEARING_SIN_LANE].abs() < 1e-6);
        assert!((candidate.features.0[CANDIDATE_FEATURE_BEARING_COS_LANE] - 1.0).abs() < 1e-6);
        assert!(
            (candidate.features.0[CANDIDATE_FEATURE_DISTANCE_LANE] - visible.distance / HEADLESS_VISION_RADIUS).abs()
                < 1e-6
        );
    }
    assert_eq!(draft.finalize(PerceptionContextBlock::empty()).unwrap(), frame);
}

#[test]
fn batch_perception_index_matches_canonical_privileged_and_grounded_frames() {
    let world = HeadlessScenarioBuilder::new(4_404)
        .agent("indexed-agent-a", OrganismId(1), pos(0.0, 0.0))
        .agent("indexed-agent-b", OrganismId(2), pos(1.0, 0.5))
        .agent("indexed-agent-c", OrganismId(3), pos(1_024.0, 0.0))
        .food("indexed-food", pos(1.5, 0.0), 0.4)
        .hazard("indexed-hazard", pos(-1.5, 0.0), 0.3)
        .build()
        .unwrap();
    let index = world.build_perception_batch_index().unwrap();
    let tick = Tick::ZERO;
    for profile in [
        SensorProfile::PrivilegedAffordanceV1,
        SensorProfile::GroundedObjectSlotsV1,
        SensorProfile::GroundedTerrainVisionV1,
    ] {
        for organism_id in [OrganismId(1), OrganismId(2), OrganismId(3)] {
            let mut canonical_world = world.clone();
            let mut indexed_world = world.clone();
            let homeostasis = HomeostaticSnapshot::baseline(tick);
            let canonical = canonical_world.perception_frame_draft(organism_id, tick, profile, homeostasis).unwrap();
            let indexed =
                indexed_world.perception_frame_draft_indexed(organism_id, tick, profile, homeostasis, &index).unwrap();
            assert_eq!(indexed, canonical, "{profile:?} organism {organism_id:?}");
        }
    }
}

