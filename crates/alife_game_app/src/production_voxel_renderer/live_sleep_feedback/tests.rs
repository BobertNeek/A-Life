//! CPU/ECS coverage of live sleep truth, identity, display following and cleanup.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, SleepPhase};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord};
use std::time::Duration;

fn authoritative_world(count: usize, phase: SleepPhase) -> HeadlessWorld {
    let mut builder = HeadlessScenarioBuilder::new(21);
    for index in 0..count {
        builder = builder.agent(
            &format!("agent{index}"),
            OrganismId(index as u64 + 1),
            Vec3f::new(index as f32 * 3.0, 0.0, 0.0),
        );
    }
    let mut world = builder.build().unwrap();
    for index in 0..count {
        let id = OrganismId(index as u64 + 1);
        let entity = world.entity_id(&format!("agent{index}")).unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let mut chemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        chemistry.homeostasis.hormones.sleep_pressure = 0.99;
        let mut record =
            WorldOrganismRecord::new(id, entity, genome, phenotype, chemistry, Tick::ZERO).unwrap();
        record.seal_sleep_phase(phase, 1, Tick::ZERO, 0).unwrap();
        world.register_organism_record(record).unwrap();
    }
    world
}

fn root_and_visual(
    row: &WorldOrganismPresentationRow,
) -> (
    ProductionCreatureAssemblyRoot,
    Fvr04ProductionCreatureVisualMarker,
) {
    (
        ProductionCreatureAssemblyRoot {
            stable_id: row.world_entity_id,
            organism_id: row.organism_id,
            display_only: true,
        },
        Fvr04ProductionCreatureVisualMarker {
            stable_id: row.world_entity_id,
            organism_id: row.organism_id,
            tile: VoxelTileCoord::new(0, 0),
            expression: CreatureExpressionState::Tired,
            // Awake Rest and Waking also use this pose: it cannot establish sleep.
            animation: CreatureAnimationState::Resting,
            lod: Fvr04CreatureLod::CompactVoxel,
            base_translation: Vec3::ZERO,
            local_offset: Vec3::ZERO,
            base_scale: Vec3::ONE,
            local_bounds: hearthling::LOCAL_BOUNDS,
            surface_height: 0.0,
            body_yaw: 0.0,
            head_yaw: 0.0,
            phase: 0.0,
        },
    )
}

fn spawn_root(app: &mut App, row: &WorldOrganismPresentationRow, pose: Transform) -> Entity {
    let (root, visual) = root_and_visual(row);
    app.world_mut()
        .spawn((root, visual, pose, Fvr04ProductionRuntimeSceneRoot))
        .id()
}

fn fixture(world: &HeadlessWorld) -> App {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(
            LiveBrainPresentationFrameResource::from_authoritative_world(world).unwrap(),
        )
        .add_systems(Update, sync);
    app
}

fn advance(app: &mut App, millis: u64) {
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(Duration::from_millis(millis));
    app.update();
}

fn cue_entities(app: &mut App) -> Vec<Entity> {
    app.world_mut()
        .query_filtered::<Entity, With<SleepCue>>()
        .iter(app.world())
        .collect()
}

fn ring_handles(app: &mut App) -> Vec<(Handle<Mesh>, Handle<StandardMaterial>)> {
    app.world_mut()
        .query::<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>()
        .iter(app.world())
        .map(|(mesh, material)| (mesh.0.clone(), material.0.clone()))
        .collect()
}

fn reseed(app: &mut App, world: &HeadlessWorld) {
    app.world_mut()
        .resource_mut::<LiveBrainPresentationFrameResource>()
        .reseed_from_loaded_world(world)
        .unwrap();
}

#[test]
fn only_authoritative_sleep_phases_mark_an_individual_sleeping() {
    for (phase, expected) in [
        (SleepPhase::Awake, false),
        (SleepPhase::EnteringSleep, true),
        (SleepPhase::Consolidating, true),
        (SleepPhase::Waking, false),
        (SleepPhase::ForcedRecoverySleep, true),
    ] {
        let world = authoritative_world(1, phase);
        let frame =
            LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &world).unwrap();
        let row = frame.organism_snapshots().remove(0);
        let (root, mut visual) = root_and_visual(&row);
        assert!(row.biochemistry.homeostasis.hormones.sleep_pressure >= 0.9);
        for animation in [
            CreatureAnimationState::Resting,
            CreatureAnimationState::Sleeping,
        ] {
            visual.animation = animation;
            assert_eq!(
                sleeping_individual(&frame, &root, &visual),
                expected,
                "{phase:?}, {animation:?}"
            );
        }
    }
}

#[test]
fn wake_missing_frame_identity_changes_and_root_removal_clear_the_whole_cue() {
    let sleeping = authoritative_world(1, SleepPhase::Consolidating);
    let awake = authoritative_world(1, SleepPhase::Awake);
    let row = sleeping.presentation_snapshot().organisms.remove(0);
    let mut app = fixture(&sleeping);
    let root = spawn_root(&mut app, &row, Transform::default());
    advance(&mut app, 0);
    assert_eq!(ring_handles(&mut app).len(), 3);
    reseed(&mut app, &awake);
    advance(&mut app, 0);
    assert!(cue_entities(&mut app).is_empty());
    assert!(ring_handles(&mut app).is_empty());
    reseed(&mut app, &sleeping);
    advance(&mut app, 0);
    assert_eq!(cue_entities(&mut app).len(), 1);
    app.world_mut()
        .remove_resource::<LiveBrainPresentationFrameResource>();
    advance(&mut app, 0);
    assert!(ring_handles(&mut app).is_empty());
    app.insert_resource(
        LiveBrainPresentationFrameResource::from_authoritative_world(&sleeping).unwrap(),
    );
    advance(&mut app, 0);
    app.world_mut()
        .get_mut::<ProductionCreatureAssemblyRoot>(root)
        .unwrap()
        .organism_id = OrganismId(2);
    advance(&mut app, 0);
    assert!(cue_entities(&mut app).is_empty());
    app.world_mut()
        .get_mut::<ProductionCreatureAssemblyRoot>(root)
        .unwrap()
        .organism_id = row.organism_id;
    advance(&mut app, 0);
    assert_eq!(cue_entities(&mut app).len(), 1);
    app.world_mut().entity_mut(root).despawn();
    advance(&mut app, 0);
    assert!(cue_entities(&mut app).is_empty());
    assert!(ring_handles(&mut app).is_empty());
}

#[test]
fn live_death_and_authoritative_retirement_clear_a_sleeping_cue() {
    let mut world = authoritative_world(1, SleepPhase::Consolidating);
    let row = world.presentation_snapshot().organisms.remove(0);
    let mut app = fixture(&world);
    spawn_root(&mut app, &row, Transform::default());
    advance(&mut app, 0);
    assert_eq!(cue_entities(&mut app).len(), 1);
    let mut record = world
        .organism_registry()
        .get(row.organism_id)
        .unwrap()
        .clone();
    record.mark_dead(Tick::ZERO).unwrap();
    world.replace_organism_record_exact(record).unwrap();
    reseed(&mut app, &world);
    advance(&mut app, 0);
    assert!(cue_entities(&mut app).is_empty());
    // Retirement requires the existing archive-before-removal manifest links.
    world
        .link_birth_manifest(
            row.organism_id,
            alife_core::Blake3Digest::from_bytes([1; 32]),
        )
        .unwrap();
    world
        .link_life_manifest(
            row.organism_id,
            alife_core::Blake3Digest::from_bytes([2; 32]),
        )
        .unwrap();
    world.retire_dead_organism(row.organism_id).unwrap();
    reseed(&mut app, &world);
    advance(&mut app, 0);
    assert!(ring_handles(&mut app).is_empty());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn runtime_scene_load_cleanup_removes_cues_and_new_scene_reads_loaded_sleep_state() {
    let sleeping = authoritative_world(1, SleepPhase::Consolidating);
    let awake = authoritative_world(1, SleepPhase::Awake);
    let row = sleeping.presentation_snapshot().organisms.remove(0);
    let mut app = fixture(&sleeping);
    let old_root = spawn_root(&mut app, &row, Transform::default());
    advance(&mut app, 0);
    let old_cue = cue_entities(&mut app)[0];
    despawn_fvr04_runtime_scene(app.world_mut());
    assert!(app.world().get_entity(old_root).is_err());
    assert!(app.world().get_entity(old_cue).is_err());
    assert!(ring_handles(&mut app).is_empty());
    reseed(&mut app, &awake);
    let new_root = spawn_root(&mut app, &row, Transform::from_xyz(20.0, 10.0, 30.0));
    advance(&mut app, 0);
    assert!(
        cue_entities(&mut app).is_empty(),
        "same IDs in an awake loaded world cannot inherit sleep"
    );
    reseed(&mut app, &sleeping);
    advance(&mut app, 0);
    let cue = cue_entities(&mut app)[0];
    assert_eq!(app.world().get::<ChildOf>(cue).unwrap().parent(), new_root);
    assert_ne!(cue, old_cue);
    assert_eq!(app.world().get::<SleepCue>(cue).unwrap().seconds, 0.0);
    assert_eq!(app.world().resource::<Assets<Mesh>>().len(), 1);
    assert_eq!(app.world().resource::<Assets<StandardMaterial>>().len(), 1);
}
