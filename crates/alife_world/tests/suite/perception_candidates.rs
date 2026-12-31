use alife_core::{
    CandidateObservationRef, HomeostaticSnapshot, OrganismId, PerceptionContextBlock, SensorProfile, Tick, Vec3f,
};
use alife_world::{
    enumerate_privileged_candidates, HeadlessScenarioBuilder, CANDIDATE_FEATURE_BEARING_COS_LANE,
    CANDIDATE_FEATURE_BEARING_SIN_LANE, CANDIDATE_FEATURE_DISTANCE_LANE, HEADLESS_VISION_RADIUS,
};

const ORGANISM: OrganismId = OrganismId(17);

#[test]
fn perception_and_candidates_share_one_authoritative_tick_and_empty_context() {
    let mut world = HeadlessScenarioBuilder::new(41)
        .agent("agent", ORGANISM, Vec3f::ZERO)
        .food("object", Vec3f::new(1.0, 0.0, 0.0), 0.7)
        .build()
        .unwrap();
    let tick = Tick::new(3);
    let homeo = HomeostaticSnapshot::baseline(tick);
    let report = world.sensory_report(ORGANISM, tick).unwrap();
    let enumerated = enumerate_privileged_candidates(&report, SensorProfile::PrivilegedAffordanceV1).unwrap();
    let draft = world.perception_frame_draft(ORGANISM, tick, SensorProfile::PrivilegedAffordanceV1, homeo).unwrap();
    let frame = world.perception_frame(ORGANISM, tick, SensorProfile::PrivilegedAffordanceV1, homeo).unwrap();
    assert_eq!(
        (
            draft.tick(),
            draft.sensory().tick,
            draft.homeostasis().tick,
            frame.tick(),
            frame.sensory().tick,
            frame.homeostasis().tick
        ),
        (tick, tick, tick, tick, tick, tick)
    );
    assert_eq!(
        (draft.body().pose.translation, draft.sensory(), draft.base_digest()),
        (report.core_snapshot.observer_position, &report.core_snapshot, frame.base_digest())
    );
    assert_eq!((draft.candidates(), frame.candidates()), (enumerated.as_slice(), enumerated.as_slice()));
    let visible = &report.visible_entities[0];
    for c in &draft.candidates()[3..8] {
        assert_eq!((c.target.entity, c.observation), (Some(visible.id), CandidateObservationRef::None));
        assert!(c.features.0[CANDIDATE_FEATURE_BEARING_SIN_LANE].abs() < 1e-6);
        assert!((c.features.0[CANDIDATE_FEATURE_BEARING_COS_LANE] - 1.0).abs() < 1e-6);
        assert!(
            (c.features.0[CANDIDATE_FEATURE_DISTANCE_LANE] - visible.distance / HEADLESS_VISION_RADIUS).abs() < 1e-6
        );
    }
    assert_eq!(draft.finalize(PerceptionContextBlock::empty()).unwrap(), frame);
}

#[test]
fn batch_perception_index_matches_canonical_privileged_and_grounded_frames() {
    let world = HeadlessScenarioBuilder::new(4_404)
        .agent("indexed-agent-a", OrganismId(1), Vec3f::ZERO)
        .agent("indexed-agent-b", OrganismId(2), Vec3f::new(1.0, 0.5, 0.0))
        .agent("indexed-agent-c", OrganismId(3), Vec3f::new(1_024.0, 0.0, 0.0))
        .food("indexed-food", Vec3f::new(1.5, 0.0, 0.0), 0.4)
        .hazard("indexed-hazard", Vec3f::new(-1.5, 0.0, 0.0), 0.3)
        .build()
        .unwrap();
    let index = world.build_perception_batch_index().unwrap();
    let homeo = HomeostaticSnapshot::baseline(Tick::ZERO);
    for profile in [
        SensorProfile::PrivilegedAffordanceV1,
        SensorProfile::GroundedObjectSlotsV1,
        SensorProfile::GroundedTerrainVisionV1,
    ] {
        for oid in [OrganismId(1), OrganismId(2), OrganismId(3)] {
            let canonical = world.clone().perception_frame_draft(oid, Tick::ZERO, profile, homeo).unwrap();
            let indexed =
                world.clone().perception_frame_draft_indexed(oid, Tick::ZERO, profile, homeo, &index).unwrap();
            assert_eq!(indexed, canonical, "{profile:?} {oid:?}");
        }
    }
}
