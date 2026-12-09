use alife_core::{
    ActionKind, CandidateObservationRef, HomeostaticSnapshot, OrganismId, PerceptionContextBlock,
    ScaffoldContractError, SensorProfile, Tick, Vec3f, MAX_ACTION_CANDIDATES,
};
use alife_world::{
    enumerate_privileged_candidates, HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld,
    CANDIDATE_FEATURE_BEARING_COS_LANE, CANDIDATE_FEATURE_BEARING_SIN_LANE,
    CANDIDATE_FEATURE_DISTANCE_LANE, HEADLESS_VISION_RADIUS,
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

fn perception_frame(
    world: &mut HeadlessWorld,
    tick: Tick,
    profile: SensorProfile,
) -> alife_core::PerceptionFrame {
    world
        .perception_frame(ORGANISM, tick, profile, HomeostaticSnapshot::baseline(tick))
        .unwrap()
}

#[test]
fn perception_and_candidates_share_one_authoritative_tick_and_empty_context() {
    let mut world = frame_world();
    let tick = Tick::new(3);
    let homeostasis = HomeostaticSnapshot::baseline(tick);
    let report = world.sensory_report(ORGANISM, tick).unwrap();
    let enumerated =
        enumerate_privileged_candidates(&report, SensorProfile::PrivilegedAffordanceV1).unwrap();

    let draft = world
        .perception_frame_draft(
            ORGANISM,
            tick,
            SensorProfile::PrivilegedAffordanceV1,
            homeostasis,
        )
        .unwrap();
    let frame = world
        .perception_frame(
            ORGANISM,
            tick,
            SensorProfile::PrivilegedAffordanceV1,
            homeostasis,
        )
        .unwrap();

    assert_eq!(draft.tick(), tick);
    assert_eq!(
        draft.body().pose.translation,
        report.core_snapshot.observer_position
    );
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
            (candidate.features.0[CANDIDATE_FEATURE_DISTANCE_LANE]
                - visible.distance / HEADLESS_VISION_RADIUS)
                .abs()
                < 1e-6
        );
    }
    assert_eq!(
        draft.finalize(PerceptionContextBlock::empty()).unwrap(),
        frame
    );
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
            let canonical = canonical_world
                .perception_frame_draft(organism_id, tick, profile, homeostasis)
                .unwrap();
            let indexed = indexed_world
                .perception_frame_draft_indexed(organism_id, tick, profile, homeostasis, &index)
                .unwrap();
            assert_eq!(indexed, canonical, "{profile:?} organism {organism_id:?}");
        }
    }
}

#[test]
fn distance_then_entity_order_is_stable_and_caps_at_four_complete_object_groups() {
    let mut world = HeadlessScenarioBuilder::new(99)
        .agent("agent", ORGANISM, pos(0.0, 0.0))
        .food("id2_d3", pos(3.0, 0.0), 0.5)
        .food("id3_d1", pos(1.0, 0.0), 0.5)
        .food("id4_d1", pos(0.0, 1.0), 0.5)
        .food("id5_d2", pos(2.0, 0.0), 0.5)
        .food("id6_d4", pos(4.0, 0.0), 0.5)
        .food("id7_d2", pos(0.0, 2.0), 0.5)
        .food("id8_d0_5", pos(0.5, 0.0), 0.5)
        .food("id9_d5", pos(5.0, 0.0), 0.5)
        .build()
        .unwrap();
    let frame = perception_frame(
        &mut world,
        Tick::new(7),
        SensorProfile::PrivilegedAffordanceV1,
    );

    assert_eq!(MAX_ACTION_CANDIDATES, 32);
    // PLAY adds a sixth operation to each complete object group. Three
    // intrinsic opportunities leave room for four such groups in the ABI.
    assert_eq!(frame.candidates().len(), 3 + 4 * 6);
    let (object_groups, remainder) = frame.candidates()[3..].as_chunks::<6>();
    assert!(remainder.is_empty());
    let retained_targets = object_groups
        .iter()
        .map(|family_group| {
            assert!(family_group
                .iter()
                .all(|candidate| candidate.observation == CandidateObservationRef::None));
            family_group[0].target.entity.unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        retained_targets,
        ["id8_d0_5", "id3_d1", "id4_d1", "id5_d2"].map(|label| world.entity_id(label).unwrap())
    );
    // The final retained object wins the equal-distance entity-ID tie.
    assert!(!retained_targets.contains(&world.entity_id("id7_d2").unwrap()));
    assert!(!retained_targets.contains(&world.entity_id("id2_d3").unwrap()));
    assert!(!retained_targets.contains(&world.entity_id("id6_d4").unwrap()));
    assert!(!retained_targets.contains(&world.entity_id("id9_d5").unwrap()));
}

#[test]
fn grounded_profile_uses_the_dedicated_physical_extractor() {
    let mut world = frame_world();
    let tick = Tick::new(19);
    let report = world.sensory_report(ORGANISM, tick).unwrap();

    assert_eq!(
        enumerate_privileged_candidates(&report, SensorProfile::GroundedObjectSlotsV1).unwrap_err(),
        ScaffoldContractError::SensorProfileMismatch
    );
    let frame = world
        .perception_frame(
            ORGANISM,
            tick,
            SensorProfile::GroundedObjectSlotsV1,
            HomeostaticSnapshot::baseline(tick),
        )
        .unwrap();
    assert_eq!(frame.grounded_object_slots().len(), 1);
    let neutral = frame
        .candidates()
        .iter()
        .find(|candidate| candidate.action_id == HeadlessActionIds::NO_MANIPULATION)
        .unwrap();
    assert_eq!(neutral.kind, ActionKind::Interact);
    assert_eq!(neutral.target.entity, None);
    assert_eq!(neutral.observation, CandidateObservationRef::None);
    let still = frame
        .candidates()
        .iter()
        .find(|candidate| candidate.action_id == HeadlessActionIds::NO_LOCOMOTION)
        .unwrap();
    assert_eq!(still.kind, ActionKind::Move);
    assert_eq!(still.target.entity, None);
    assert_eq!(still.target.position, None);
    assert_eq!(still.observation, CandidateObservationRef::None);
    let no_posture = frame
        .candidates()
        .iter()
        .find(|candidate| candidate.action_id == HeadlessActionIds::NO_POSTURE)
        .unwrap();
    assert_eq!(no_posture.kind, ActionKind::Hold);
    assert_eq!(no_posture.target.entity, None);
    assert_eq!(no_posture.observation, CandidateObservationRef::None);
    assert!(frame
        .sensory()
        .channels
        .visual_affordance
        .iter()
        .all(|value| *value == 0.0));
}

#[test]
fn invalid_organism_and_mismatched_homeostasis_tick_are_rejected() {
    let mut world = frame_world();
    let tick = Tick::new(29);

    assert_eq!(
        world
            .perception_frame(
                OrganismId(999),
                tick,
                SensorProfile::PrivilegedAffordanceV1,
                HomeostaticSnapshot::baseline(tick),
            )
            .unwrap_err(),
        ScaffoldContractError::InvalidId
    );
    assert_eq!(
        world
            .perception_frame(
                ORGANISM,
                tick,
                SensorProfile::PrivilegedAffordanceV1,
                HomeostaticSnapshot::baseline(Tick::new(30)),
            )
            .unwrap_err(),
        ScaffoldContractError::InvalidPerceptionFrame
    );
}
