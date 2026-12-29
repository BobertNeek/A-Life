//! CPU/ECS coverage of live care truth, identity, display following and cleanup.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, FoundationWeightAsset, SensorProfile};
use alife_world::{
    create_canonical_new_game, CanonicalNewGameConfig, HeadlessScenarioBuilder, HeadlessWorld, OrganismLifecycle,
    WorldOrganismRecord,
};
use std::time::Duration;

#[test]
fn care_stays_by_the_ear_in_island_and_portrait_views_as_the_body_grows() {
    use bevy::camera::{ComputedCameraValues, PerspectiveProjection, RenderTargetInfo};
    use bevy::math::UVec2;
    let body = Vec3::new(99.25, 9.84, 186.4);
    let root = Transform::from_translation(body)
        .with_rotation(Quat::from_rotation_y(0.8))
        .with_scale(Vec3::new(1.27, 1.30, 1.20));
    let field = crate::terrain_lighting::production_follow_camera_transform(
        Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
        30.,
        body,
    );
    let ortho = |height| {
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical { viewport_height: 30. },
            scale: height / 30.,
            ..OrthographicProjection::default_3d()
        })
    };
    let mut previous_ear = None;
    for stage in [0.58, 0.68, 0.88, 1.0] {
        for (view, mut lens, wide) in [
            (field, ortho(30.), true),
            (encounter_camera(field, body, 0.8, 1.), ortho(camera_navigation::ENCOUNTER_HEIGHT), false),
            (
                field_portrait(island::field_view(body), body, 1.23, stage, 1.),
                Projection::Perspective(PerspectiveProjection { fov: 0.55, ..default() }),
                false,
            ),
        ] {
            lens.update(1920., 1080.);
            let cam = Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1920, 1080), scale_factor: 1. }),
                    clip_from_view: lens.get_clip_from_view(),
                    ..default()
                },
                ..default()
            };
            let project = |p| cam.world_to_viewport(&GlobalTransform::from(view), p).unwrap();
            let pose = CuePose::new(&root, hearthling::LOCAL_BOUNDS, stage, Some((&view, &lens, &cam)), CueSide::Care);
            let point = |p| project(root.transform_point(pose.transform(0.).transform_point(pose.facing * p)));
            let center = point(Vec3::ZERO);
            let width = point(Vec3::X * GLYPH_WIDTH) - center;
            let height = point(Vec3::Y * GLYPH_WIDTH) - center;
            let feet = project(body);
            let top = project(body + Vec3::Y * (stage * 1.05 * root.scale.y));
            let ear = feet.lerp(top, 0.76);
            assert!((35.9..=64.1).contains(&width.x));
            assert!(width.y.abs() < 0.1 && height.x.abs() < 0.1 && (width.x + height.y).abs() < 0.1);
            assert!((ear.y - center.y).abs() < 0.55 * width.x);
            let clearance = ear.x - center.x - 0.56 * width.x;
            let body_height = feet.y - top.y;
            assert!(clearance > 0.32 * body_height && clearance < 0.62 * body_height + 5.);
            assert!(center.y - 0.56 * width.x > 120. && center.y + 0.6 * width.x < 990.);
            if wide {
                let label = project(body + Vec3::Y * (stage * 1.75));
                assert!(center.y - 0.56 * width.x > label.y);
            } else if matches!(lens, Projection::Orthographic(_)) {
                if let Some(prev) = previous_ear {
                    assert!(center.y < prev);
                }
                previous_ear = Some(center.y);
                if stage == 0.58 {
                    // 1080p stroke capture: baby between x=870..1040 and y=505..695.
                    assert!((815.0..860.).contains(&center.x) && (525.0..590.).contains(&center.y));
                }
            }
        }
    }
}

fn cared_game() -> HeadlessWorld {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(&CanonicalNewGameConfig::phase3(240_824, 1).unwrap(), &foundation).unwrap().world
}

fn receipt_row(kind: PlayerCareKind, tick: u64) -> WorldOrganismPresentationRow {
    let mut world = HeadlessScenarioBuilder::new(21).agent("agent", OrganismId(1), Vec3f::ZERO).build().unwrap();
    let entity = world.entity_id("agent").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        21,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let chemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(OrganismId(1), entity, genome, phenotype, chemistry, Tick::ZERO).unwrap(),
        )
        .unwrap();
    let mut row = world.presentation_snapshot().organisms.remove(0);
    row.last_player_care = alife_world::PresentationEvidence::Observed {
        value: alife_world::PlayerCareReceipt {
            kinds: alife_world::PlayerCareKindSet::single(kind),
            applied_tick: Tick::new(tick),
            praise_signal_before: 0.10,
            praise_signal_after: 0.42,
            loneliness_before: 0.61,
            loneliness_after: 0.55,
        },
        tick: Tick::new(tick),
    };
    row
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
            expression: CreatureExpressionState::Neutral,
            animation: CreatureAnimationState::Idle,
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
fn care_receipt_validation_display_expiry_and_replacement_work() {
    let row = receipt_row(PlayerCareKind::Pet, 3);
    let (root, visual) = root_and_visual(&row);
    assert_eq!(
        cared_row(&root, &visual, Some(&row.object), Some(&row)).map(|r| r.display_kind()),
        Some(Some(PlayerCareKind::Pet))
    );
    assert!(
        cared_row(&root, &visual, None, Some(&row)).is_none()
            && cared_row(&root, &visual, Some(&row.object), None).is_none()
    );

    let bad_row_cases: [fn(&mut WorldOrganismPresentationRow, &ProductionCreatureAssemblyRoot); 8] = [
        |r, rt| r.world_entity_id = WorldEntityId(rt.stable_id.raw() + 1),
        |r, rt| r.organism_id = OrganismId(rt.organism_id.raw() + 1),
        |r, rt| r.object.id = WorldEntityId(rt.stable_id.raw() + 1),
        |r, _| r.object.kind = WorldObjectKind::Food,
        |r, _| r.object.organism_id = None,
        |r, rt| r.object.organism_id = Some(OrganismId(rt.organism_id.raw() + 1)),
        |r, _| r.lifecycle = OrganismLifecycle::Dead { death_tick: Tick::ZERO },
        |r, _| r.last_player_care = alife_world::PresentationEvidence::Unknown,
    ];
    for mutate in bad_row_cases {
        let mut bad = row.clone();
        mutate(&mut bad, &root);
        assert!(cared_row(&root, &visual, Some(&row.object), Some(&bad)).is_none());
    }
    let bad_obj_cases: [fn(&mut alife_world::WorldObject, &ProductionCreatureAssemblyRoot); 4] = [
        |o, rt| o.id = WorldEntityId(rt.stable_id.raw() + 1),
        |o, _| o.kind = WorldObjectKind::Food,
        |o, _| o.organism_id = None,
        |o, rt| o.organism_id = Some(OrganismId(rt.organism_id.raw() + 1)),
    ];
    for mutate in bad_obj_cases {
        let mut obj = row.object.clone();
        mutate(&mut obj, &root);
        assert!(cared_row(&root, &visual, Some(&obj), Some(&row)).is_none());
    }
    assert!(cared_row(
        &root,
        &Fvr04ProductionCreatureVisualMarker { stable_id: WorldEntityId(root.stable_id.raw() + 1), ..visual },
        Some(&row.object),
        Some(&row)
    )
    .is_none());
    assert!(cared_row(
        &root,
        &Fvr04ProductionCreatureVisualMarker { organism_id: OrganismId(root.organism_id.raw() + 1), ..visual },
        Some(&row.object),
        Some(&row)
    )
    .is_none());
    assert!(cared_row(
        &ProductionCreatureAssemblyRoot { organism_id: OrganismId(2), ..root },
        &visual,
        Some(&row.object),
        Some(&row)
    )
    .is_none());
    let empty = LiveBrainPresentationFrame::try_new(Vec::new(), Tick::ZERO, Vec::new()).unwrap();
    assert!(cared_receipt(&empty, &root, &visual).is_none());

    // End-to-end receipt -> glyph spawn -> expiry -> no replay -> fresh receipt replacement
    let mut world = cared_game();
    let (organism, entity) = world.organism_entity_ids()[0];
    let pos = world.entity(entity).unwrap().position;
    world.queue_player_care(organism, pos, false).unwrap();
    let tick = world.try_advance_tick().unwrap();
    assert_eq!(world.last_player_care(organism).unwrap().applied_tick, tick);
    let frame = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &world).unwrap();
    let frame_row = frame.organism_snapshots().remove(0);
    let (fr, fv) = root_and_visual(&frame_row);
    assert_eq!(cared_receipt(&frame, &fr, &fv).map(|r| r.display_kind()), Some(Some(PlayerCareKind::Pet)));

    let mut app = App::new();
    app.insert_resource(Time::<()>::default())
        .insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap())
        .add_systems(Update, sync);
    let icons = ["touch", "praise", "scold", "slap"].map(|name| (name, Handle::<Image>::default()));
    prepare_art(app.world_mut(), &BTreeMap::from(icons));
    let spawned_root = app.world_mut().spawn((fr, fv, Transform::default(), Fvr04ProductionRuntimeSceneRoot)).id();
    let advance = |app: &mut App, ms: u64| {
        app.world_mut().resource_mut::<Time>().advance_by(Duration::from_millis(ms));
        app.update();
    };
    let cues = |app: &mut App| -> Vec<Entity> {
        app.world_mut().query_filtered::<Entity, With<CareCue>>().iter(app.world()).collect()
    };
    let icon = |app: &App, cue: Entity| -> &'static str {
        let child = app.world().get::<Children>(cue).unwrap()[0];
        let rim = app.world().get::<Children>(child).unwrap()[0];
        for entity in [cue, child, rim] {
            assert_eq!(app.world().get::<bevy::picking::Pickable>(entity), Some(&bevy::picking::Pickable::IGNORE));
        }
        for entity in [child, rim] {
            assert!(app.world().get::<bevy::light::NotShadowCaster>(entity).is_some());
        }
        assert!(app.world().get::<bevy::prelude::Text2d>(child).is_none());
        app.world().get::<CareGlyph>(child).unwrap().icon()
    };

    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(
        c.len() == 1
            && app.world().get::<ChildOf>(c[0]).unwrap().parent() == spawned_root
            && icon(&app, c[0]) == "touch"
    );
    advance(&mut app, 4_000);
    assert!(cues(&mut app).is_empty());
    advance(&mut app, 5_000);
    assert!(cues(&mut app).is_empty());

    world.queue_player_care(organism, pos, true).unwrap();
    world.try_advance_tick().unwrap();
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&world).unwrap();
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "praise");

    // Pausing just after a response freezes the bob. The icon still expires
    // and the same receipt cannot flash again as play resumes.
    let mut ux = super::super::care_dock::tests::ux();
    ux.settings.paused = true;
    ux.animation_speed = 1.0;
    app.insert_resource(ux);
    advance(&mut app, 2_000);
    assert_eq!(app.world().get::<CareCue>(c[0]).unwrap().seconds, 0.);
    advance(&mut app, 1_100);
    assert!(cues(&mut app).is_empty());
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
    advance(&mut app, 100);
    assert!(cues(&mut app).is_empty());
    app.world_mut().remove_resource::<Fvr05ProductionUxStateResource>();

    // Tick reversal / world reload resets badge history so lower-tick care displays again.
    let mut earlier = cared_game();
    let (org2, ent2) = earlier.organism_entity_ids()[0];
    let pos2 = earlier.entity(ent2).unwrap().position;
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    advance(&mut app, 0);
    assert!(cues(&mut app).is_empty());

    earlier.queue_player_care(org2, pos2, false).unwrap();
    earlier.try_advance_tick().unwrap();
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "touch");

    // Explicit reload epoch reset also clears active cues and allows fresh replay at same tick.
    advance(&mut app, 4_000);
    assert!(cues(&mut app).is_empty());
    reset(app.world_mut());
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "touch");

    // A paused Continue uses the saved tick. The receipt still exists, but
    // the glyph cannot be replayed past its lifetime even with a fresh epoch.
    let receipt = earlier.last_player_care(org2).unwrap().applied_tick;
    for _ in 1..CARE_GLYPH_TICKS {
        earlier.try_advance_tick().unwrap();
    }
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    advance(&mut app, 0);
    assert_eq!(cues(&mut app).len(), 1);
    earlier.try_advance_tick().unwrap();
    assert_eq!(earlier.last_player_care(org2).unwrap().applied_tick, receipt);
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    reset(app.world_mut());
    advance(&mut app, 0);
    assert!(cues(&mut app).is_empty());

    earlier.queue_player_care(org2, earlier.entity(ent2).unwrap().position, true).unwrap();
    earlier.try_advance_tick().unwrap();
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "praise");
}
