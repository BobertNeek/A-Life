use alife_core::{CandidateObservationRef, HomeostaticSnapshot, OrganismId, SensorProfile, Tick, Vec3f};
use alife_world::{
    GroundedPhysicalProperties, HeadlessScenarioBuilder, HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind,
};

const ORGANISM: OrganismId = OrganismId(1);

fn spawn_berry(world: &mut HeadlessWorld, x: f32, chemical: [f32; 3], temperature: f32) -> alife_core::WorldEntityId {
    let id = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            nutrition: 0.5,
            ..WorldEditorSpawnSpec::simple("berry", WorldObjectKind::Food, Vec3f::new(x, 0.0, 0.0), 0.2)
        })
        .unwrap();
    let mut props = GroundedPhysicalProperties::deterministic_for_kind(WorldObjectKind::Food, 11);
    props.chemical = chemical;
    props.surface_temperature = temperature;
    world.set_grounded_physical_properties(id, props).unwrap();
    id
}

#[test]
fn small_visible_food_within_tactile_contact_radius_exposes_slot_contact_chemistry_and_candidate_features() {
    let mut world = HeadlessScenarioBuilder::new(83_001).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
    let (chemical, temp) = ([0.8, 0.4, 0.6], 0.35_f32);
    let food = spawn_berry(&mut world, 0.5, chemical, temp);
    for profile in [SensorProfile::GroundedTerrainVisionV1, SensorProfile::GroundedTerrainObjectPortsV2] {
        let homeo = HomeostaticSnapshot::baseline(Tick::ZERO);
        let frame = world.clone().perception_frame(ORGANISM, Tick::ZERO, profile, homeo).unwrap();
        let mut indexed = world.clone();
        let index = indexed.build_perception_batch_index().unwrap();
        let draft = indexed.perception_frame_draft_indexed(ORGANISM, Tick::ZERO, profile, homeo, &index).unwrap();
        assert_eq!((draft.grounded_object_slots(), draft.sensory()), (frame.grounded_object_slots(), frame.sensory()));
        let tc = frame.sensory().channels.tactile_contact;
        assert!(tc[0] == 1.0 && (tc[3] - temp).abs() < 1e-6 && tc[5] == 0.0 && tc[6] == 0.0);
        assert_eq!(frame.grounded_object_slots().len(), 1);
        let slot = &frame.grounded_object_slots()[0];
        assert!(slot.contact == 1.0 && slot.chemical == chemical && (slot.temperature - temp).abs() < 1e-6);
        let cand = frame
            .candidates()
            .iter()
            .find(|c| c.target.entity == Some(food) && matches!(c.observation, CandidateObservationRef::ObjectSlot(_)))
            .unwrap();
        assert!(
            cand.features.0[18] == 1.0
                && cand.features.0[15..18] == chemical
                && (cand.features.0[21] - temp).abs() < 1e-6
        );
    }
}

#[test]
fn outside_contact_radius_never_leaks_source_chemistry_or_temperature_but_keeps_anonymous_smell() {
    for distance_x in [0.8_f32, 2.5_f32] {
        let mut world = HeadlessScenarioBuilder::new(83_001).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
        let food = spawn_berry(&mut world, distance_x, [0.8, 0.4, 0.6], 0.5);
        let frame = world
            .perception_frame(
                ORGANISM,
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        assert_eq!(
            (frame.sensory().channels.tactile_contact[0], frame.sensory().channels.tactile_contact[3]),
            (0.0, 0.0)
        );
        assert!(frame.sensory().channels.smell_chemistry.iter().any(|&v| v > 0.0));
        let slot = &frame.grounded_object_slots()[0];
        assert_eq!((slot.contact, slot.chemical, slot.temperature), (0.0, [0.0; 3], 0.0));
        let cand = frame.candidates().iter().find(|c| c.target.entity == Some(food)).unwrap();
        assert_eq!((cand.features.0[18], &cand.features.0[15..18], cand.features.0[21]), (0.0, &[0.0; 3][..], 0.0));
    }
}
