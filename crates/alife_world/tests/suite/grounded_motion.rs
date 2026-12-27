use alife_core::{
    memory_query::MEMORY_TERRAIN_MOTION_PROFILE_LANE, CandidateObservationRef, HomeostaticSnapshot,
    MemoryQueryEncoderV2, OrganismId, Quatf, SensorProfile, Tick, Vec3f, MEMORY_BODY_RANGE, MEMORY_TARGET_RANGE,
};
use alife_world::{
    enumerate_grounded_candidates, GroundedSensorExtractor, HeadlessScenarioBuilder, HeadlessWorld,
    TrackedObjectRegistry,
};

const ACTOR: OrganismId = OrganismId(1);
const MOTION: SensorProfile = SensorProfile::GroundedTerrainMotionV3;

fn moving_scene() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(83_020)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .toy("ball", Vec3f::new(1.5, 0., 0.5), true)
        .build()
        .unwrap();
    for (name, velocity) in [("actor", Vec3f::new(0.1, 0., 0.)), ("ball", Vec3f::new(-0.05, 0.025, 0.125))] {
        let id = world.entity_id(name).unwrap();
        let mut properties = world.entity(id).unwrap().grounded_physical;
        properties.velocity = velocity;
        world.set_grounded_physical_properties(id, properties).unwrap();
    }
    world
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 2e-6, "{actual:?} vs {expected:?}");
    }
}

#[test]
fn motion_matches_bearing_under_rotation_and_subtracts_before_saturation() {
    let world = moving_scene();
    let mut snapshot = world.physical_observation_snapshot(ACTOR, Tick::ZERO).unwrap();
    for degrees in [0_f32, 90., -90., 180., 37., -142.] {
        let yaw = degrees.to_radians();
        snapshot.observer_pose.rotation = Quatf::new(0., (yaw * 0.5).sin(), 0., (yaw * 0.5).cos());
        let (s, c) = yaw.sin_cos();
        let rotate = |forward, up, left| Vec3f::new(c * forward - s * left, up, s * forward + c * left);
        snapshot.visible[0].position = rotate(3., 0., 4.);
        snapshot.observer_velocity.linear = rotate(0.1, 0., 0.);
        for (object, relative) in [
            (rotate(0.1, 0., 0.), [0., 0., 0.]),
            (Vec3f::ZERO, [-0.5, 0., 0.]),
            (rotate(-0.1, 0., 0.), [-1., 0., 0.]),
            (rotate(0.05, 0.025, 0.075), [-0.25, 0.125, 0.375]),
            (rotate(0.25, -0.3, -0.4), [0.75, -1., -1.]),
            (rotate(0.35, 0.3, 0.4), [1., 1., 1.]),
        ] {
            snapshot.visible[0].properties.velocity = object;
            let mut tracker = TrackedObjectRegistry::new(world.seed(), 16).unwrap();
            let view = GroundedSensorExtractor::extract_for_profile(&snapshot, &mut tracker, MOTION).unwrap();
            let slot = view.slots()[0];
            close(&slot.bearing, &[0.8, 0.6]);
            close(&slot.relative_velocity, &relative);
            close(&slot.proprioception, &[0.5, 0.]);
            assert_eq!(view.body().velocity, snapshot.observer_velocity);
            let body = view.body().neural_projection(MOTION).velocity.linear;
            close(&[body.x, body.y, body.z], &[0.5, 0., 0.]);
            assert!(enumerate_grounded_candidates(&view, SensorProfile::GroundedTerrainVisionV1, None).is_err());
            let legacy = GroundedSensorExtractor::extract(&snapshot, &mut tracker).unwrap();
            assert!(enumerate_grounded_candidates(&legacy, MOTION, None).is_err());
            let v = snapshot.observer_velocity.linear;
            let expected = [(object.x - v.x) / 4., (object.y - v.y) / 4., (object.z - v.z) / 4.];
            assert_eq!(legacy.slots()[0].relative_velocity.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

#[test]
fn motion_slots_candidates_memory_and_indexed_perception_agree() {
    let mut world = moving_scene();
    let mut indexed = world.clone();
    let homeostasis = HomeostaticSnapshot::baseline(Tick::ZERO);
    let index = indexed.build_perception_batch_index().unwrap();
    let indexed = indexed.perception_frame_draft_indexed(ACTOR, Tick::ZERO, MOTION, homeostasis, &index).unwrap();
    let draft = world.perception_frame_draft(ACTOR, Tick::ZERO, MOTION, homeostasis).unwrap();
    assert_eq!(draft, indexed);
    let slot = draft.grounded_object_slots()[0];
    close(&slot.relative_velocity, &[-0.75, 0.125, 0.625]);
    close(&slot.proprioception, &[0.5, 0.]);
    let peripheral = alife_world::grounded_peripheral_summaries(draft.grounded_object_slots()).unwrap();
    close(&[peripheral[0].salience.peripheral_intensity.raw()], &[0.96875_f32.sqrt()]);
    let mut count = 0;
    for candidate in draft.candidates() {
        let query = MemoryQueryEncoderV2::encode_candidate(&draft, candidate).unwrap();
        assert_eq!(query.features()[MEMORY_TERRAIN_MOTION_PROFILE_LANE], 1.0);
        close(&query.features()[MEMORY_BODY_RANGE], &[0.5, 0., 0., 0., 0., 0.]);
        assert_eq!(query.features()[MEMORY_TARGET_RANGE], candidate.features.0);
        if candidate.observation == CandidateObservationRef::ObjectSlot(0) {
            assert_eq!(candidate.features.0[3..6], slot.relative_velocity);
            assert_eq!(candidate.features.0[19..21], slot.proprioception);
            count += 1;
        }
    }
    assert_eq!(count, 6);
}

#[test]
fn legacy_motion_frames_are_bit_exact() {
    // These worlds include both observer and target motion. Freeze the base
    // and context-bound frame separately so either ABI change is visible.
    for (profile, base, final_frame) in [
        (
            SensorProfile::PrivilegedAffordanceV1,
            [7822208542627264607, 15493922216157331130, 18251587351338346617, 117686886884479459],
            [1366027370546670558, 2484882826728613698, 1159563009544506763, 629518060702584304],
        ),
        (
            SensorProfile::GroundedObjectSlotsV1,
            [9536830435911933925, 4369248339700920549, 5403821353967405289, 16529388445638047240],
            [10384705642443352687, 3515906950967416715, 13984358565419516683, 17034070454541845980],
        ),
        (
            SensorProfile::GroundedTerrainVisionV1,
            [1849713861048994345, 12632262124199540306, 14578714769585560213, 2837477702516677187],
            [17649959834599060215, 18009312969401819012, 12160371072373819052, 13276490544272845575],
        ),
        (
            SensorProfile::GroundedTerrainObjectPortsV2,
            [2039918682317448440, 17805636430412780973, 6476842900435213287, 7107822182310347651],
            [2958510903519325307, 10690605508353984164, 5189948986596910422, 15772345514241385600],
        ),
    ] {
        let frame = moving_scene()
            .perception_frame(ACTOR, Tick::ZERO, profile, HomeostaticSnapshot::baseline(Tick::ZERO))
            .unwrap();
        assert_eq!(frame.base_digest().0, base, "{profile:?} base");
        assert_eq!(frame.frame_digest().0, final_frame, "{profile:?} frame");
    }
}
