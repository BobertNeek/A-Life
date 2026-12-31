use alife_core::{CandidateObservationRef, HomeostaticSnapshot, OrganismId, SensorProfile, Tick, Vec3f};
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
    let food =
        spawn_small(&mut world, "berry", WorldObjectKind::Food, Vec3f::new(0.5, 0.0, 0.0), 0.2, chemical, temperature);

    for profile in [SensorProfile::GroundedTerrainVisionV1, SensorProfile::GroundedTerrainObjectPortsV2] {
        let mut canonical = world.clone();
        let mut indexed = world.clone();
        let tick = Tick::ZERO;
        let homeostasis = HomeostaticSnapshot::baseline(tick);
        let frame = canonical.perception_frame(ORGANISM, tick, profile, homeostasis).unwrap();
        let index = indexed.build_perception_batch_index().unwrap();
        let indexed_draft =
            indexed.perception_frame_draft_indexed(ORGANISM, tick, profile, homeostasis, &index).unwrap();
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
        let frame = world
            .perception_frame(ORGANISM, Tick::ZERO, SensorProfile::GroundedTerrainVisionV1, homeostasis)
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
    }
}

