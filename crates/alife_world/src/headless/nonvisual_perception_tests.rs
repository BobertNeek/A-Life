use super::*;
use std::cell::Cell;

const OBSERVER: OrganismId = OrganismId(1);

thread_local! {
    static OBJECT_EVALUATIONS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn record_object_evaluation() {
    OBJECT_EVALUATIONS.with(|count| count.set(count.get() + 1));
}

fn reset_evaluations() {
    OBJECT_EVALUATIONS.with(|count| count.set(0));
}

fn evaluations() -> usize {
    OBJECT_EVALUATIONS.with(Cell::get)
}

fn sparse_world(position: Vec3f, remote_count: usize) -> HeadlessWorld {
    let mut builder = HeadlessScenarioBuilder::new(71_016).agent("observer", OBSERVER, position);
    for index in 0..remote_count {
        builder = builder.food(
            &format!("remote-{index}"),
            Vec3f::new(1_024.0 + index as f32 * 16.0, 0.0, 1_024.0),
            0.1,
        );
    }
    builder.build().unwrap()
}

fn insert_food(
    world: &mut HeadlessWorld,
    label: &str,
    position: Vec3f,
    chemical: [f32; 2],
) -> WorldEntityId {
    let id = world
        .insert_object(SpawnSpec {
            label,
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            nutrition: 0.1,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        })
        .unwrap();
    world
        .objects
        .get_mut(&id.raw())
        .unwrap()
        .grounded_physical
        .chemical = [chemical[0], chemical[1], 0.0];
    id
}

fn assert_packet_matches(world: &HeadlessWorld) -> (PerceptionFrameDraft, usize, usize) {
    let index = world.build_perception_batch_index().unwrap();
    let mut canonical_world = world.clone();
    let mut indexed_world = world.clone();
    let tick = world.tick();
    let homeostasis = HomeostaticSnapshot::baseline(tick);
    reset_evaluations();
    let canonical = canonical_world
        .perception_frame_draft(
            OBSERVER,
            tick,
            SensorProfile::GroundedTerrainVisionV1,
            homeostasis,
        )
        .unwrap();
    let canonical_evaluations = evaluations();
    reset_evaluations();
    let indexed = indexed_world
        .perception_frame_draft_indexed(
            OBSERVER,
            tick,
            SensorProfile::GroundedTerrainVisionV1,
            homeostasis,
            &index,
        )
        .unwrap();
    let indexed_evaluations = evaluations();
    assert_eq!(
        indexed.sensory().channels.as_flat_array().map(f32::to_bits),
        canonical
            .sensory()
            .channels
            .as_flat_array()
            .map(f32::to_bits),
        "all sensory float bits must match",
    );
    assert_eq!(indexed.candidates(), canonical.candidates());
    assert_eq!(
        indexed.grounded_object_slots(),
        canonical.grounded_object_slots()
    );
    assert_eq!(indexed, canonical, "complete perception draft must match");
    assert_eq!(
        serde_json::to_vec(&indexed).unwrap(),
        serde_json::to_vec(&canonical).unwrap()
    );
    (indexed, canonical_evaluations, indexed_evaluations)
}

#[test]
fn default_food_keeps_a_directional_scent_among_walls_and_peers() {
    let mut builder = HeadlessScenarioBuilder::new(71_016)
        .agent("observer", OBSERVER, Vec3f::ZERO)
        .agent("peer", OrganismId(2), Vec3f::new(-1.0, 0.0, -1.0));
    for i in 0..24 {
        builder = builder.obstacle(
            &format!("wall-{i}"),
            Vec3f::new(i as f32 * 0.5 - 6.0, 0.0, 1.0),
            0.35,
        );
    }
    let sense = |world: &HeadlessWorld| {
        assert_packet_matches(world)
            .0
            .sensory()
            .channels
            .smell_chemistry
    };
    assert_eq!(&sense(&builder.world)[4..8], &[0.0; 4]);
    let world = builder
        .food("meal", Vec3f::new(0.0, 0.0, 3.0), 0.6)
        .build()
        .unwrap();
    let smell = sense(&world);
    assert!(smell[4] > smell[5] && smell[5] > 0.0);
    assert_eq!(&smell[6..8], &[0.0; 2]);
}

#[test]
fn indexed_nonvisual_rear_occluded_odor_and_touch_keep_hidden_targets_hidden() {
    let mut world = sparse_world(Vec3f::ZERO, 128);
    insert_food(
        &mut world,
        "rear-odor",
        Vec3f::new(-2.0, 0.0, 2.0),
        [0.2, -0.1],
    );
    let contact = insert_food(
        &mut world,
        "rear-contact",
        Vec3f::new(-0.5, 0.0, -0.2),
        [0.0; 2],
    );
    world
        .objects
        .get_mut(&contact.raw())
        .unwrap()
        .grounded_physical
        .surface_temperature = -0.7;
    let (draft, _, indexed) = assert_packet_matches(&world);
    assert_eq!(indexed, 2);
    assert!(draft.grounded_object_slots().is_empty());
    assert!(draft
        .candidates()
        .iter()
        .all(|candidate| candidate.target.entity.is_none()));
    assert_eq!(draft.sensory().channels.tactile_contact[0], 1.0);
    assert_eq!(draft.sensory().channels.tactile_contact[4], 0.7);
    assert!(draft.sensory().channels.smell_chemistry[0] > 0.0);
}

#[test]
fn indexed_nonvisual_far_possession_and_duplicate_membership_are_retained_once() {
    let mut world = sparse_world(Vec3f::ZERO, 128);
    let far = insert_food(
        &mut world,
        "far-carried",
        Vec3f::new(10_000.0, 0.0, 0.0),
        [0.1, -0.1],
    );
    let local = insert_food(
        &mut world,
        "local-carried",
        Vec3f::new(0.4, 0.0, 0.0),
        [0.1, -0.1],
    );
    for id in [far, local] {
        world.objects.get_mut(&id.raw()).unwrap().carried_by = Some(OBSERVER);
    }
    let index = world.build_perception_batch_index().unwrap();
    let candidates = world
        .indexed_nonvisual_objects(world.agent_for(OBSERVER).unwrap(), &index)
        .unwrap()
        .unwrap();
    assert_eq!(
        candidates
            .iter()
            .filter(|object| object.id == local)
            .count(),
        1
    );
    assert_eq!(
        candidates.iter().filter(|object| object.id == far).count(),
        1
    );
    let (draft, _, indexed) = assert_packet_matches(&world);
    assert_eq!(indexed, 2);
    assert_eq!(draft.sensory().channels.tactile_contact[2], 1.0);
}

// Reuse the existing index; assert_packet_matches rebuilds it for each capture.

#[test]
fn indexed_nonvisual_dense_own_cell_never_bypasses_snapshot_validation() {
    let mut world = sparse_world(Vec3f::ZERO, 31);
    for object in world.objects.values_mut() {
        object.position = Vec3f::ZERO;
    }
    let index = world.build_perception_batch_index().unwrap();
    let observer = world.agent_for(OBSERVER).unwrap();
    assert!(world
        .indexed_nonvisual_objects(observer, &index)
        .unwrap()
        .is_none());
    for mutation in 0..3 {
        let mut stale = index.clone();
        match mutation {
            0 => stale.world_seed ^= 1,
            1 => stale.world_tick = Tick(stale.world_tick.0 + 1),
            _ => stale.object_count += 1,
        }
        assert_eq!(
            world
                .indexed_nonvisual_objects(observer, &stale)
                .unwrap_err(),
            ScaffoldContractError::InvalidPerceptionFrame,
        );
    }
}

#[test]
fn real_intervening_wall_still_blocks_target_temperature_touch() {
    let mut world = sparse_world(Vec3f::ZERO, 128);
    let target = insert_food(
        &mut world,
        "warm-target",
        Vec3f::new(0.7, 0.0, 0.0),
        [0.0; 2],
    );
    world
        .objects
        .get_mut(&target.raw())
        .unwrap()
        .grounded_physical
        .surface_temperature = 0.8;
    let wall = insert_food(&mut world, "blocker", Vec3f::new(0.35, 0.0, 0.0), [0.0; 2]);
    let object = world.objects.get_mut(&wall.raw()).unwrap();
    object.kind = WorldObjectKind::Obstacle;
    object.radius = 0.1;
    object.grounded_physical.surface_temperature = 0.0;
    let (draft, _, _) = assert_packet_matches(&world);
    assert_eq!(draft.sensory().channels.tactile_contact[0], 1.0);
    assert_eq!(draft.sensory().channels.tactile_contact[3], 0.0);
    world.objects.get_mut(&wall.raw()).unwrap().consumed = true;
    let (clear, _, _) = assert_packet_matches(&world);
    assert_eq!(clear.sensory().channels.tactile_contact[3], 0.8);
}
