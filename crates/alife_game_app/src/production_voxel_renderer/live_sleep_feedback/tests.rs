//! CPU/ECS coverage of live sleep truth, identity, display following and cleanup.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, SleepPhase};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord};
use std::time::Duration;

#[test]
fn sleep_rings_climb_clear_of_the_face_and_remain_round_when_the_body_turns() {
    let body = Vec3::new(99.25, 9.84, 186.4);
    let field = crate::terrain_lighting::production_follow_camera_transform(
        Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
        30.,
        body,
    );
    let camera = Camera::default();
    for (view, span) in [(field, 30.), (encounter_camera(field, body, 0.8, 1.), camera_navigation::ENCOUNTER_HEIGHT)] {
        let lens = Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical { viewport_height: span },
            ..OrthographicProjection::default_3d()
        });
        for yaw in [0.0, 1.1, 2.7] {
            let root = Transform::from_translation(body)
                .with_rotation(Quat::from_rotation_y(yaw))
                .with_scale(Vec3::new(1.35, 1.28, 1.15));
            let pose =
                CuePose::new(&root, hearthling::LOCAL_BOUNDS, 0.58, Some((&view, &lens, &camera)), CueSide::Sleep);
            let screen = |p: Vec3| (view.rotation.inverse() * (p - body)).truncate() * (1080. / span);
            let head = screen(body + Vec3::Y * (0.58 * 1.75));
            for seconds in [0., 1.2, 3.6] {
                let anchor = pose.transform(seconds);
                let mut previous = Vec2::ZERO;
                for index in 0..3 {
                    let ring = bubble_transform(pose.facing, seconds, index);
                    let project = |p| screen(root.transform_point(anchor.transform_point(ring.transform_point(p))));
                    let center = project(Vec3::ZERO);
                    let right = project(Vec3::X) - center;
                    let up = project(Vec3::Y) - center;
                    assert!(right.y.abs() < 0.02 && up.x.abs() < 0.02 && (right.x - up.y).abs() < 0.02);
                    assert!(right.x > 3. && center.x - right.x > 0.30 * 1080. / span);
                    assert!(center.y + up.y < head.y + 2.);
                    if index > 0 {
                        assert!(center.x > previous.x && center.y > previous.y);
                    }
                    previous = center;
                }
            }
        }
    }
}

fn authoritative_world(phase: SleepPhase) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(21).agent("agent0", OrganismId(1), Vec3f::ZERO).build().unwrap();
    let entity = world.entity_id("agent0").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        21,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let mut chemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    chemistry.homeostasis.hormones.sleep_pressure = 0.99;
    let mut record = WorldOrganismRecord::new(OrganismId(1), entity, genome, phenotype, chemistry, Tick::ZERO).unwrap();
    record.seal_sleep_phase(phase, 1, Tick::ZERO, 0).unwrap();
    world.register_organism_record(record).unwrap();
    world
}

fn root_and_visual(
    row: &WorldOrganismPresentationRow,
) -> (ProductionCreatureAssemblyRoot, Fvr04ProductionCreatureVisualMarker) {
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

#[test]
fn sleep_phase_cue_lifecycle_death_and_scene_reload_stay_authoritative() {
    for (phase, expected) in [
        (SleepPhase::Awake, false),
        (SleepPhase::EnteringSleep, true),
        (SleepPhase::Consolidating, true),
        (SleepPhase::Waking, false),
        (SleepPhase::ForcedRecoverySleep, true),
    ] {
        let world = authoritative_world(phase);
        let frame = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &world).unwrap();
        let row = frame.organism_snapshots().remove(0);
        let (root, mut visual) = root_and_visual(&row);
        assert!(row.biochemistry.homeostasis.hormones.sleep_pressure >= 0.9);
        for anim in [CreatureAnimationState::Resting, CreatureAnimationState::Sleeping] {
            visual.animation = anim;
            assert_eq!(sleeping_individual(&frame, &root, &visual), expected);
        }
    }

    let (mut sleeping, awake) =
        (authoritative_world(SleepPhase::Consolidating), authoritative_world(SleepPhase::Awake));
    let row = sleeping.presentation_snapshot().organisms.remove(0);
    let mut app = App::new();
    app.insert_resource(Time::<()>::default())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&sleeping).unwrap())
        .add_systems(Update, sync);
    let spawn = |app: &mut App, pose| {
        let (r, v) = root_and_visual(&row);
        app.world_mut().spawn((r, v, pose, Fvr04ProductionRuntimeSceneRoot)).id()
    };
    let tick = |app: &mut App| {
        app.world_mut().resource_mut::<Time>().advance_by(Duration::from_millis(0));
        app.update();
    };
    let cues = |app: &mut App| -> Vec<Entity> {
        app.world_mut().query_filtered::<Entity, With<SleepCue>>().iter(app.world()).collect()
    };
    let rings = |app: &mut App| {
        app.world_mut().query::<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>().iter(app.world()).count()
    };
    let reseed = |app: &mut App, w: &HeadlessWorld| {
        app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(w).unwrap()
    };

    // Wake, missing frame, identity mismatch, and root removal clear cues
    let root = spawn(&mut app, Transform::default());
    tick(&mut app);
    assert_eq!(rings(&mut app), 3);
    let cue = cues(&mut app)[0];
    for &ring in app.world().get::<Children>(cue).unwrap() {
        assert_eq!(app.world().get::<bevy::picking::Pickable>(ring), Some(&bevy::picking::Pickable::IGNORE));
        assert!(app.world().get::<bevy::light::NotShadowCaster>(ring).is_some());
    }
    reseed(&mut app, &awake);
    tick(&mut app);
    assert!(cues(&mut app).is_empty() && rings(&mut app) == 0);
    reseed(&mut app, &sleeping);
    tick(&mut app);
    assert_eq!(cues(&mut app).len(), 1);
    app.world_mut().remove_resource::<LiveBrainPresentationFrameResource>();
    tick(&mut app);
    assert_eq!(rings(&mut app), 0);
    app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&sleeping).unwrap());
    tick(&mut app);
    app.world_mut().get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(2);
    tick(&mut app);
    assert!(cues(&mut app).is_empty());
    app.world_mut().get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = row.organism_id;
    tick(&mut app);
    assert_eq!(cues(&mut app).len(), 1);
    app.world_mut().entity_mut(root).despawn();
    tick(&mut app);
    assert!(cues(&mut app).is_empty() && rings(&mut app) == 0);

    // Scene reload cleanup & fresh loaded sleep state
    #[cfg(feature = "gpu-runtime")]
    {
        let old_root = spawn(&mut app, Transform::default());
        tick(&mut app);
        let old_cue = cues(&mut app)[0];
        despawn_fvr04_runtime_scene(app.world_mut());
        assert!(
            app.world().get_entity(old_root).is_err()
                && app.world().get_entity(old_cue).is_err()
                && rings(&mut app) == 0
        );
        reseed(&mut app, &awake);
        let new_root = spawn(&mut app, Transform::from_xyz(20.0, 10.0, 30.0));
        tick(&mut app);
        assert!(cues(&mut app).is_empty());
        reseed(&mut app, &sleeping);
        tick(&mut app);
        let cue = cues(&mut app)[0];
        assert!(app.world().get::<ChildOf>(cue).unwrap().parent() == new_root && cue != old_cue);
        assert!(
            app.world().get::<SleepCue>(cue).unwrap().seconds == 0.0
                && app.world().resource::<Assets<Mesh>>().len() == 1
                && app.world().resource::<Assets<StandardMaterial>>().len() == 1
        );
    }

    // Death and authoritative retirement clear cue
    let mut rec = sleeping.organism_registry().get(row.organism_id).unwrap().clone();
    rec.mark_dead(Tick::ZERO).unwrap();
    sleeping.replace_organism_record_exact(rec).unwrap();
    reseed(&mut app, &sleeping);
    tick(&mut app);
    assert!(cues(&mut app).is_empty());
    sleeping.link_birth_manifest(row.organism_id, alife_core::Blake3Digest::from_bytes([1; 32])).unwrap();
    sleeping.link_life_manifest(row.organism_id, alife_core::Blake3Digest::from_bytes([2; 32])).unwrap();
    sleeping.retire_dead_organism(row.organism_id).unwrap();
    reseed(&mut app, &sleeping);
    tick(&mut app);
    assert_eq!(rings(&mut app), 0);
}
