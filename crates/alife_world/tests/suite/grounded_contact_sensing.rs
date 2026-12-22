use alife_core::{
    CandidateObservationRef, HomeostaticSnapshot, OrganismId, SensorProfile, Tick, Vec3f,
};
use alife_world::{
    GroundedPhysicalProperties, HeadlessScenarioBuilder, HeadlessWorld, LocomotionLimits, TerrainData,
    WorldEditorSpawnSpec, WorldObjectKind, WorldTerrain,
};

const ORGANISM: OrganismId = OrganismId(1);
const CANDIDATE_CHEMICAL_LANES: std::ops::Range<usize> = 15..18;
const CANDIDATE_CONTACT_LANE: usize = 18;
const CANDIDATE_TEMPERATURE_LANE: usize = 21;

fn base_world() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(83_001).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap()
}

fn spawn_small(
    world: &mut HeadlessWorld,
    label: &str,
    kind: WorldObjectKind,
    position: Vec3f,
    radius: f32,
    chemical: [f32; 3],
    temperature: f32,
) -> alife_core::WorldEntityId {
    let id = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: label.to_owned(),
            kind,
            organism_id: None,
            position,
            nutrition: if kind == WorldObjectKind::Food { 0.5 } else { 0.0 },
            hazard_pain: if kind == WorldObjectKind::Hazard { 0.3 } else { 0.0 },
            radius,
            token_id: None,
        })
        .unwrap();
    let mut props = GroundedPhysicalProperties::deterministic_for_kind(kind, 11);
    props.chemical = chemical;
    props.surface_temperature = temperature;
    world.set_grounded_physical_properties(id, props).unwrap();
    id
}

#[test]
fn small_visible_food_within_tactile_contact_radius_exposes_slot_contact_chemistry_and_candidate_features() {
    let mut world = base_world();
    let chemical = [0.8, 0.4, 0.6];
    let temperature = 0.35;
    let food = spawn_small(&mut world, "berry", WorldObjectKind::Food, Vec3f::new(0.5, 0.0, 0.0), 0.2, chemical, temperature);

    for profile in [SensorProfile::GroundedTerrainVisionV1, SensorProfile::GroundedTerrainObjectPortsV2] {
        let mut canonical = world.clone();
        let mut indexed = world.clone();
        let tick = Tick::ZERO;
        let homeostasis = HomeostaticSnapshot::baseline(tick);
        let (frame, availability) =
            canonical.perception_frame_with_availability_v1(ORGANISM, profile, homeostasis).unwrap();
        let index = indexed.build_perception_batch_index().unwrap();
        let indexed_draft = indexed.perception_frame_draft_indexed(ORGANISM, tick, profile, homeostasis, &index).unwrap();
        assert_eq!(indexed_draft.grounded_object_slots(), frame.grounded_object_slots());
        assert_eq!(indexed_draft.sensory(), frame.sensory());

        assert_eq!(frame.sensory().channels.tactile_contact[0], 1.0);
        assert!((frame.sensory().channels.tactile_contact[3] - temperature).abs() < 1e-6);
        assert_eq!(frame.sensory().channels.tactile_contact[5], 0.0);
        assert_eq!(frame.sensory().channels.tactile_contact[6], 0.0);

        assert_eq!(frame.grounded_object_slots().len(), 1);
        let slot = &frame.grounded_object_slots()[0];
        assert_eq!(slot.contact, 1.0);
        assert_eq!(slot.chemical, chemical);
        assert!((slot.temperature - temperature).abs() < 1e-6);

        let candidate = frame
            .candidates()
            .iter()
            .find(|c| c.target.entity == Some(food) && matches!(c.observation, CandidateObservationRef::ObjectSlot(_)))
            .expect("visible contacted object has grounded candidates");
        assert_eq!(candidate.features.0[CANDIDATE_CONTACT_LANE], 1.0);
        assert_eq!(candidate.features.0[CANDIDATE_CHEMICAL_LANES], chemical);
        assert!((candidate.features.0[CANDIDATE_TEMPERATURE_LANE] - temperature).abs() < 1e-6);

        assert_eq!(availability.sources().len(), 1);
        assert_eq!(availability.sources()[0].known_groups(), 7 | 8 | 16);
    }
}

#[test]
fn outside_contact_radius_never_leaks_source_chemistry_or_temperature_but_keeps_anonymous_smell() {
    for distance_x in [0.8_f32, 2.5_f32] {
        let mut world = base_world();
        let food = spawn_small(
            &mut world,
            "berry",
            WorldObjectKind::Food,
            Vec3f::new(distance_x, 0.0, 0.0),
            0.2,
            [0.8, 0.4, 0.6],
            0.5,
        );
        let homeostasis = HomeostaticSnapshot::baseline(Tick::ZERO);
        let (frame, availability) = world
            .perception_frame_with_availability_v1(ORGANISM, SensorProfile::GroundedTerrainVisionV1, homeostasis)
            .unwrap();
        assert_eq!(frame.sensory().channels.tactile_contact[0], 0.0, "distance {distance_x}");
        assert_eq!(frame.sensory().channels.tactile_contact[3], 0.0, "distance {distance_x}");
        assert!(frame.sensory().channels.smell_chemistry.iter().any(|&v| v > 0.0), "anonymous smell preserved");

        let slot = &frame.grounded_object_slots()[0];
        assert_eq!(slot.contact, 0.0, "distance {distance_x}");
        assert_eq!(slot.chemical, [0.0; 3], "distance {distance_x}");
        assert_eq!(slot.temperature, 0.0, "distance {distance_x}");

        let candidate = frame
            .candidates()
            .iter()
            .find(|c| c.target.entity == Some(food))
            .expect("distant visible object has candidates");
        assert_eq!(candidate.features.0[CANDIDATE_CONTACT_LANE], 0.0);
        assert_eq!(candidate.features.0[CANDIDATE_CHEMICAL_LANES], [0.0; 3]);
        assert_eq!(candidate.features.0[CANDIDATE_TEMPERATURE_LANE], 0.0);
        assert_eq!(availability.sources()[0].known_groups(), 7);
    }
}

#[test]
fn occlusion_and_field_of_view_gate_slot_contact_without_leaking_blocked_or_behind_objects() {
    // Transparent obstacle blocks physical contact to food behind it, while the obstacle itself is contacted.
    let mut world = base_world();
    let glass = spawn_small(
        &mut world,
        "glass",
        WorldObjectKind::Obstacle,
        Vec3f::new(0.25, 0.0, 0.0),
        0.2,
        [0.1, 0.0, 0.0],
        0.4,
    );
    world.editor_set_optical_opacity(glass, 0.0).unwrap();
    let behind_glass = spawn_small(
        &mut world,
        "berry",
        WorldObjectKind::Food,
        Vec3f::new(0.5, 0.0, 0.0),
        0.2,
        [0.9, 0.5, 0.7],
        0.8,
    );
    let homeostasis = HomeostaticSnapshot::baseline(Tick::ZERO);
    let frame = world
        .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    assert_eq!(frame.grounded_object_slots().len(), 2);
    let slot_for = |entity| {
        let slot_index = frame
            .candidates()
            .iter()
            .find_map(|c| match (c.target.entity == Some(entity), c.observation) {
                (true, CandidateObservationRef::ObjectSlot(idx)) => Some(idx),
                _ => None,
            })
            .expect("candidate for entity");
        frame.grounded_object_slots().iter().find(|s| s.slot_index == slot_index).unwrap()
    };
    let glass_slot = slot_for(glass);
    assert_eq!(glass_slot.contact, 1.0);
    assert!((glass_slot.temperature - 0.4).abs() < 1e-6);
    let food_slot = slot_for(behind_glass);
    assert_eq!(food_slot.contact, 0.0);
    assert_eq!(food_slot.chemical, [0.0; 3]);
    assert_eq!(food_slot.temperature, 0.0);

    // Low terrain AABB blocks ground-level line of contact even when the eye sees over it.
    let mut curb_world = base_world();
    let terrain = WorldTerrain::new(
        TerrainData {
            width: 5,
            depth: 5,
            origin_x: -2.0,
            origin_z: -2.0,
            spacing: 1.0,
            heights: vec![0.0; 25],
            obstacles: vec![[0.2, -1.0, 0.3, 1.0, 0.0, 0.35]],
            water_level: None,
        },
        LocomotionLimits::default(),
    )
    .unwrap();
    curb_world.enable_terrain_for_new_game(terrain, Vec3f::ZERO).unwrap();
    spawn_small(&mut curb_world, "curbed", WorldObjectKind::Food, Vec3f::new(0.5, 0.0, 0.0), 0.2, [0.9, 0.4, 0.6], 0.5);
    let curb_frame = curb_world
        .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    assert_eq!(curb_frame.sensory().channels.tactile_contact[0], 0.0);
    assert_eq!(curb_frame.grounded_object_slots().len(), 1);
    assert_eq!(curb_frame.grounded_object_slots()[0].contact, 0.0);
    assert_eq!(curb_frame.grounded_object_slots()[0].chemical, [0.0; 3]);
    assert_eq!(curb_frame.grounded_object_slots()[0].temperature, 0.0);

    // Object behind the agent triggers body tactile contact but never leaks into visual slots.
    let mut rear_world = base_world();
    spawn_small(&mut rear_world, "rear", WorldObjectKind::Food, Vec3f::new(-0.5, 0.0, 0.0), 0.2, [0.9, 0.4, 0.6], 0.5);
    let rear_frame = rear_world
        .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    assert_eq!(rear_frame.sensory().channels.tactile_contact[0], 1.0);
    assert!(rear_frame.grounded_object_slots().is_empty());
}

#[test]
fn nonfood_small_objects_share_physical_contact_and_other_profiles_keep_existing_contract() {
    let homeostasis = HomeostaticSnapshot::baseline(Tick::ZERO);
    // Portable toys and non-painful thermal hazards use the tactile reach envelope.
    for (label, kind, pain, chem, temp) in [
        ("ball", WorldObjectKind::Ball, 0.0, [0.0, 0.0, 0.25], -0.2),
        ("thermal-hazard", WorldObjectKind::Hazard, 0.0, [-0.8, 0.0, -0.5], 0.6),
    ] {
        let mut world = base_world();
        let id = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: label.to_owned(),
                kind,
                organism_id: None,
                position: Vec3f::new(0.5, 0.0, 0.0),
                nutrition: 0.0,
                hazard_pain: pain,
                radius: 0.2,
                token_id: None,
            })
            .unwrap();
        let mut props = GroundedPhysicalProperties::deterministic_for_kind(kind, 11);
        props.chemical = chem;
        props.surface_temperature = temp;
        world.set_grounded_physical_properties(id, props).unwrap();
        let vision = world
            .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
            .unwrap();
        assert_eq!(vision.grounded_object_slots()[0].contact, 1.0, "{label}");
        assert_eq!(vision.grounded_object_slots()[0].chemical, chem, "{label}");
        assert!((vision.grounded_object_slots()[0].temperature - temp).abs() < 1e-6, "{label}");

        // GroundedObjectSlotsV1 retains its raw-radius contact contract.
        let legacy_slots = world
            .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedObjectSlotsV1, homeostasis)
            .unwrap();
        assert_eq!(legacy_slots.grounded_object_slots()[0].contact, 0.0, "{label} legacy profile");
    }

    // Painful hazards match their exact physical damage surface (radius): stepping
    // cleanly clear immediately clears both visible-slot and body tactile contact.
    for (x, expected_contact) in [(0.30_f32, 1.0_f32), (0.40_f32, 0.0_f32)] {
        let mut world = base_world();
        spawn_small(&mut world, "spike", WorldObjectKind::Hazard, Vec3f::new(x, 0.0, 0.0), 0.35, [-0.8, 0.0, -0.5], 0.4);
        let vision = world
            .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
            .unwrap();
        assert_eq!(vision.grounded_object_slots()[0].contact, expected_contact, "painful hazard at x={x}");
        assert_eq!(vision.sensory().channels.tactile_contact[0], expected_contact, "tactile at x={x}");
    }

    // Solid obstacles keep visible-slot contact tight (radius + body_radius = 0.70m)
    // so passing a doorway post at 0.72m never triggers phantom wall grabs, while
    // body tactile_contact[0] keeps whisker reach (0.75m) so bodies stopped just
    // outside a wall by swept-sphere collision still feel the wall ahead.
    let mut wall_world = base_world();
    spawn_small(&mut wall_world, "post", WorldObjectKind::Obstacle, Vec3f::new(0.72, 0.0, 0.0), 0.35, [0.0; 3], 0.0);
    let wall_vision = wall_world
        .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    assert_eq!(wall_vision.grounded_object_slots()[0].contact, 0.0);
    assert_eq!(wall_vision.sensory().channels.tactile_contact[0], 1.0);
}
