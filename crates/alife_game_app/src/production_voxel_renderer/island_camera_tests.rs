//! CPU/ECS camera-clamp checks, without renderer, window, or GPU plugins.
use super::*;
use bevy::ecs::change_detection::Tick;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::window::PrimaryWindow;

fn flat_terrain(height: f32) -> alife_world::WorldTerrain {
    alife_world::WorldTerrain::new(
        alife_world::TerrainData {
            width: 2,
            depth: 2,
            origin_x: 0.0,
            origin_z: 0.0,
            spacing: 1.0,
            heights: vec![height; 4],
            obstacles: vec![],
            water_level: None,
        },
        Default::default(),
    )
    .unwrap()
}

fn down_camera(p: Vec3) -> Transform {
    Transform::from_translation(p).looking_at(p - Vec3::Y, Vec3::Z)
}

fn orthographic(viewport_height: f32) -> Projection {
    Projection::Orthographic(OrthographicProjection {
        near: 0.1,
        far: 10000.0,
        scaling_mode: ScalingMode::FixedVertical { viewport_height },
        ..OrthographicProjection::default_3d()
    })
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn playing_a_new_island_frames_the_nursery_but_preserves_distance_presets_and_orbit() {
    for (extent, height) in [(9.8, 9.8), (17.2, 14.), (30., 14.), (40., 14.)] {
        for scale in [0.70, 1.0, 1.45] {
            let mut lens = orthographic(extent);
            let Projection::Orthographic(p) = &mut lens else { unreachable!() };
            p.scale = scale;
            camera_navigation::frame_nursery(&mut lens);
            assert!((view_height(&lens) - height * scale).abs() < 1e-4);
        }
    }
    let mut lens = Projection::Perspective(PerspectiveProjection { fov: 0.81, ..default() });
    camera_navigation::frame_nursery(&mut lens);
    assert!(matches!(lens, Projection::Perspective(p) if p.fov == 0.81));
}

#[test]
fn returning_portrait_uses_the_residents_current_tile_and_gives_a_carried_creature_priority() {
    let resident = |n, x| {
        let tile = VoxelTileCoord::new(x, 182);
        StableVoxelObjectRef {
            stable_id: Some(WorldEntityId(n)),
            kind: StableVoxelRefKind::Creature,
            tile: Some(tile),
            chunk: VoxelChunkCoord::for_tile(16, tile),
        }
    };
    let founder = resident(1, 92);
    let child = resident(1530, 115);
    let portrait = |held, saved| camera_navigation::returning_portrait([founder, child].into_iter(), held, saved);
    let pear = Some(WorldEntityId(1529));
    assert_eq!(portrait(None, child.stable_id), Some(child));
    assert_eq!(portrait(pear, child.stable_id), Some(child));
    assert_eq!(portrait(child.stable_id, founder.stable_id), Some(child));
    assert_eq!(portrait(founder.stable_id, child.stable_id), Some(founder));
    assert_eq!(portrait(None, pear), None);
    assert_eq!(portrait(None, Some(WorldEntityId(77))), None);
    assert_eq!(portrait(None, None), None);
}

#[test]
fn arrival_frames_a_resident_away_from_the_coast_without_inheriting_portrait_zoom() {
    use Fvr03ProductionVoxelCameraMode::{Orbit, OrthographicIsometric};
    let target = Vec3::new(76.2, 9.8, -30.1);
    let focus = target + Vec3::Y * 0.70;
    for scale in [0.75, 1.0, 1.25] {
        let mut pose = down_camera(Vec3::new(-100., 10., 3.));
        let mut lens = orthographic(1.2);
        camera_navigation::arrival_view(&mut pose, &mut lens, OrthographicIsometric, 32., scale, target);
        assert!(pose.forward().dot((focus - pose.translation).normalize()) > 0.99999);
        assert!((view_height(&lens) - 32. * scale).abs() < 1e-4);
        let mut lens = Projection::Perspective(PerspectiveProjection { fov: 0.25, ..default() });
        camera_navigation::arrival_view(&mut pose, &mut lens, Orbit, 32., scale, target);
        assert!(pose.forward().dot((focus - pose.translation).normalize()) > 0.99999);
        assert!(
            (pose.translation.distance(focus) - field_view(target).translation.distance(focus) * scale).abs() < 1e-4
        );
        assert!(matches!(lens, Projection::Perspective(p) if p.fov == FIELD_FOV));
    }
}

fn fixture(active: bool) -> App {
    let mut app = App::new();
    app.add_systems(Update, constrain_camera);
    if active {
        app.insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.0)));
    }
    app
}

fn spawn_camera(app: &mut App, tf: Transform, proj: Projection) -> Entity {
    app.world_mut()
        .spawn((Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric }, tf, proj))
        .id()
}

fn changed_tick<T: Component>(app: &App, e: Entity) -> Tick {
    app.world().entity(e).get_ref::<T>().unwrap().last_changed()
}
fn ortho_scale(w: &World, cam: Entity) -> f32 {
    let Projection::Orthographic(p) = w.get::<Projection>(cam).unwrap() else { unreachable!() };
    p.scale
}
fn set_ortho_scale(w: &mut World, cam: Entity, s: f32) {
    let Projection::Orthographic(p) = &mut *w.get_mut::<Projection>(cam).unwrap() else { unreachable!() };
    p.scale = s;
}

fn camera_scene(profile_id: ProductionFrontendProfileId) -> Fvr03ProductionVoxelSceneResource {
    Fvr03ProductionVoxelSceneResource {
        schema: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
        schema_version: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA_VERSION,
        snapshot_schema: "CPU camera fixture".into(),
        profile_id,
        population: 1,
        renderer_profile: String::new(),
        backend_id: FVR10_RENDERER_BACKEND_ID,
        uses_internal_voxel_terrain_mesh: false,
        visible_chunk_count: 0,
        resident_chunk_count: 0,
        tile_mesh_count: 0,
        creature_render_count: 0,
        creature_material_bucket_count: 0,
        creature_lod: Fvr04CreatureLod::CompactVoxel,
        creature_root_count: 0,
        creature_part_entity_count: 0,
        creature_join_cover_count: 0,
        creature_part_family_count: 0,
        creature_mixed_assembly_count: 0,
        creature_shared_mesh_handle_count: 0,
        selection_ref_count: 0,
        dirty_chunk_count: 0,
        estimated_resident_bytes: 0,
        draw_radius_chunks: 0,
        target_fps: 30,
        performance_artifact_path: None,
        material_counts: BTreeMap::new(),
        average_resource_bias: 0.,
        average_hazard_pressure: 0.,
        production_dressing_count: 0,
        production_vfx_marker_count: 0,
        production_gpu_vfx_emitter_count: 0,
        production_vfx_budget_state: "CPU fixture",
        production_visuals_display_only: true,
        production_vfx_uses_hanabi_gpu_particles: false,
        mesh_stats: Fvr09TerrainMeshStats {
            mode: Fvr09MesherMode::LayeredGridQuads,
            visible_voxels: 0,
            naive_visible_faces: 0,
            emitted_quads: 0,
            face_reduction_ratio: 0.,
            remesh_time_micros: 0,
            dirty_chunks: 0,
            cached_chunks: 0,
            skipped_chunks: 0,
            remesh_budget_chunks_per_frame: 0,
            material_palette_version: "fixture",
            vertex_color_face_variation: false,
            top_side_color_separation: false,
            variation_bucket_count: 0,
            cache_key: String::new(),
        },
        visible_tiles: BTreeSet::new(),
        visible_chunks: BTreeSet::new(),
        tile_summaries_by_tile: BTreeMap::new(),
        creature_refs_by_tile: BTreeMap::new(),
        selection_positions_by_raw_id: BTreeMap::new(),
    }
}

#[test]
fn field_camera_clearance_and_first_pass_clip_repair() {
    let pose = Transform::from_xyz(0., 0.58, 0.);
    let lens = PerspectiveProjection { near: 0.12, fov: 1.1, aspect_ratio: 16. / 9., ..default() };
    assert!(field_camera_floor(&pose, &lens, |_| 0.) < pose.translation.y);
    assert!(field_camera_floor(&pose, &lens, |_| 2.) >= 2.42);
    let bank = |at: Vec2| (at.x * 3. - at.y * 4.).max(0.);
    let drop = lens.near * (0.5 * lens.fov).tan();
    assert!(field_camera_floor(&pose, &lens, bank) > bank(Vec2::new(drop * lens.aspect_ratio, -lens.near)) + drop);

    let mut app = fixture(false);
    let island = alife_world::island_v2_terrain();
    let bed = island.surface().height(99.25, 188.).unwrap();
    app.insert_resource(creature_grounding::SelectedTerrain(island));
    let low =
        spawn_camera(&mut app, Transform::from_xyz(99.25, bed + 0.81, 188.), Projection::Perspective(lens.clone()));
    let buried = spawn_camera(&mut app, Transform::from_xyz(99.25, bed - 0.02, 188.), Projection::Perspective(lens));
    app.update();
    assert_eq!(app.world().get::<Transform>(low).unwrap().translation.y, bed + 0.81);
    assert!(app.world().get::<Transform>(buried).unwrap().translation.y >= bed + 0.42);

    let mut app = fixture(true);
    let orig = down_camera(Vec3::new(-2.0, 10.0, 2.0)).with_scale(Vec3::new(2.0, 3.0, 4.0));
    let mut ortho = orthographic(30.0);
    if let Projection::Orthographic(p) = &mut ortho {
        (p.near, p.far, p.scale, p.viewport_origin) = (-7.0, 12.0, 2.0, Vec2::new(0.25, 0.75));
    }
    let persp = PerspectiveProjection { near: 0.7, far: 1234.0, ..default() };
    let (oe, pe) =
        (spawn_camera(&mut app, orig, ortho), spawn_camera(&mut app, orig, Projection::Perspective(persp.clone())));
    let expected = [oe, pe].map(|e| {
        let mut exp = *app.world().get::<Transform>(e).unwrap();
        constrain_to_surface(
            &mut exp,
            view_height(app.world().get::<Projection>(e).unwrap()),
            app.world().resource::<creature_grounding::SelectedTerrain>().0.surface(),
        );
        exp
    });
    let ptick = changed_tick::<Projection>(&app, pe);
    app.update();
    for (e, exp) in [oe, pe].into_iter().zip(expected) {
        let act = app.world().get::<Transform>(e).unwrap();
        assert_eq!(act.translation.to_array().map(f32::to_bits), exp.translation.to_array().map(f32::to_bits));
        assert!(act.rotation == orig.rotation && act.scale == orig.scale && act.translation.y >= 245.0);
    }
    let Projection::Orthographic(p) = app.world().get::<Projection>(oe).unwrap() else { panic!() };
    assert_eq!((p.near, p.far, p.scale, p.viewport_origin), (0.1, 10000.0, 2.0, Vec2::new(0.25, 0.75)));
    let Projection::Perspective(p) = app.world().get::<Projection>(pe).unwrap() else { panic!() };
    assert_eq!((p.near, p.far, changed_tick::<Projection>(&app, pe)), (persp.near, persp.far, ptick));
}

#[test]
fn camera_mode_reset_and_wheel_input_precedence() {
    use bevy::ecs::schedule::{LogLevel, ScheduleBuildSettings};
    for profile in ProductionFrontendProfileId::all() {
        for terrain_bound in [false, true] {
            let extent = production_camera_extent(*profile);
            let mut app = fixture(terrain_bound);
            app.init_resource::<ButtonInput<KeyCode>>()
                .add_message::<MouseWheel>()
                .insert_resource(camera_scene(*profile))
                .add_systems(
                    Update,
                    camera_view_input_systems().in_set(ProductionVoxelPresentationSet::Input).before(constrain_camera),
                )
                .edit_schedule(Update, |s| {
                    s.set_build_settings(ScheduleBuildSettings { ambiguity_detection: LogLevel::Error, ..default() });
                });
            let win = app.world_mut().spawn((Window { focused: true, ..default() }, PrimaryWindow)).id();
            let cam = spawn_camera(&mut app, down_camera(Vec3::new(0.5, 300.0, 0.5)), orthographic(extent));
            let (near, far) = if terrain_bound { (9.8 / extent, 1600.0 / extent) } else { (0.35, 3.5) };
            for (key, zoom, exp) in [
                (KeyCode::KeyO, near, near),
                (KeyCode::KeyI, far, far),
                (KeyCode::KeyR, far, 1.0),
                (KeyCode::KeyR, near, 1.0),
            ] {
                set_ortho_scale(app.world_mut(), cam, zoom);
                let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                keys.reset_all();
                keys.press(key);
                app.update();
                assert_eq!(ortho_scale(app.world(), cam), exp);
                assert_eq!(
                    app.world().get::<Fvr03ProductionVoxelCamera>(cam).unwrap().mode,
                    if key == KeyCode::KeyO {
                        Fvr03ProductionVoxelCameraMode::Orbit
                    } else {
                        Fvr03ProductionVoxelCameraMode::OrthographicIsometric
                    }
                );
            }
            for wheel in [-1.0, 1.0] {
                set_ortho_scale(app.world_mut(), cam, if wheel < 0.0 { far } else { near });
                let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                keys.reset_all();
                keys.press(KeyCode::KeyR);
                app.world_mut().write_message(MouseWheel {
                    phase: bevy::input::touch::TouchPhase::Moved,
                    unit: MouseScrollUnit::Line,
                    x: 0.0,
                    y: wheel,
                    window: win,
                });
                app.update();
                assert_eq!(ortho_scale(app.world(), cam), 1.0);
                app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
                app.update();
                assert_eq!(ortho_scale(app.world(), cam), 1.0);
            }
            app.world_mut().write_message(MouseWheel {
                phase: bevy::input::touch::TouchPhase::Moved,
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: -1.0,
                window: win,
            });
            app.update();
            let s = ortho_scale(app.world(), cam);
            assert!(s > 1.0 && s < 1.2);
            for key in [KeyCode::KeyI, KeyCode::KeyO] {
                set_ortho_scale(app.world_mut(), cam, 1.0);
                let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                keys.reset_all();
                keys.press(key);
                app.world_mut().write_message(MouseWheel {
                    phase: bevy::input::touch::TouchPhase::Moved,
                    unit: MouseScrollUnit::Line,
                    x: 0.0,
                    y: -1.0,
                    window: win,
                });
                app.update();
                let s = ortho_scale(app.world(), cam);
                assert!(s > 1.0 && s < 1.2);
            }
        }
    }
    #[cfg(feature = "gpu-runtime")]
    {
        use crate::production_voxel_renderer::{camera_navigation_only_between_ticks, drive_camera_between_ticks};
        let profile = ProductionFrontendProfileId::MinimumSettings30x30;
        let mut app = fixture(false);
        app.init_resource::<ButtonInput<KeyCode>>()
            .add_message::<MouseWheel>()
            .insert_resource(camera_scene(profile))
            .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: None })
            .add_systems(Update, camera_view_input_systems().before(constrain_camera));
        let cam = spawn_camera(
            &mut app,
            down_camera(Vec3::new(1., 50., 1.)),
            orthographic(production_camera_extent(profile)),
        );
        let w = app.world_mut();
        let win = w.spawn((Window { focused: true, ..default() }, PrimaryWindow)).id();
        w.write_message(MouseWheel {
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.,
            y: -3.,
            window: win,
        });
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyR);
        assert!(camera_navigation_only_between_ticks(w));
        drive_camera_between_ticks(w);
        assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled && ortho_scale(w, cam) == 1.);
        w.resource_mut::<ButtonInput<KeyCode>>().clear();
        w.run_schedule(Update);
        assert_eq!(ortho_scale(w, cam), 1.);
    }
}

#[test]
fn wheel_keeps_pointer_ground_in_place_but_respects_follow_and_ui() {
    let mut app = App::new();
    app.add_message::<MouseWheel>()
        .add_systems(Update, camera_navigation::zoom_camera)
        .insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.)))
        .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None });
    let mut window = Window { focused: true, ..default() };
    window.resolution.set(1280., 720.);
    let cursor = Vec2::new(850., 420.);
    window.set_cursor_position(Some(cursor));
    let win = app.world_mut().spawn((window, PrimaryWindow)).id();
    let cam = spawn_camera(&mut app, down_camera(Vec3::new(0.5, 40., 0.5)), orthographic(20.));
    app.world_mut().entity_mut(cam).insert(Camera::default());
    let scroll = |app: &mut App, y| {
        app.world_mut().write_message(MouseWheel {
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.,
            y,
            window: win,
        });
        app.update();
    };
    let ground = |w: &World| {
        let pose = w.get::<Transform>(cam).unwrap();
        let p = (cursor - Vec2::new(640., 360.)) * (20. * ortho_scale(w, cam) / 720.);
        pose.translation.with_y(0.) + *pose.right() * p.x - *pose.up() * p.y
    };
    let before = ground(app.world());
    scroll(&mut app, 3.);
    assert!(ortho_scale(app.world(), cam) < 1.);
    assert!(ground(app.world()).distance(before) < 1e-4);
    let parked = *app.world().get::<Transform>(cam).unwrap();
    app.world_mut().resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = true;
    scroll(&mut app, -3.);
    assert!((ortho_scale(app.world(), cam) - 1.).abs() < 1e-5);
    assert_eq!(*app.world().get::<Transform>(cam).unwrap(), parked);
    let hud = app.world_mut().spawn(UiPointer::Hovered).id();
    let scale = ortho_scale(app.world(), cam);
    scroll(&mut app, 2.);
    app.world_mut().despawn(hud);
    app.update();
    assert_eq!(ortho_scale(app.world(), cam), scale);
}

#[test]
fn parked_edge_and_interrupted_drags_cannot_steal_the_camera() {
    use bevy::input::{mouse::MouseButtonInput, ButtonState, InputPlugin};
    let mut app = App::new();
    let mut time = Time::<()>::default();
    time.advance_by(std::time::Duration::from_millis(40));
    app.add_plugins(InputPlugin)
        .insert_resource(time)
        .insert_resource(camera_scene(ProductionFrontendProfileId::Balanced1080p))
        .insert_resource(Fvr04ProductionCreatureFollowResource {
            enabled: true,
            target_stable_id: Some(WorldEntityId(8)),
        })
        .init_resource::<god_hand::HandInteraction>()
        .add_systems(Update, camera_navigation::pan_camera);
    let mut window = Window { focused: true, ..default() };
    window.resolution.set(1280., 720.);
    let win = app.world_mut().spawn((window, PrimaryWindow)).id();
    let initial = Transform::from_xyz(0., 15., 20.).looking_at(Vec3::ZERO, Vec3::Y);
    let cam = spawn_camera(&mut app, initial, orthographic(20.));
    let at = |app: &mut App, x| {
        app.world_mut().get_mut::<Window>(win).unwrap().set_cursor_position(Some(Vec2::new(x, 320.)));
        app.update();
    };
    let button = |app: &mut App, button, state| {
        app.world_mut().write_message(MouseButtonInput { button, state, window: win });
    };
    at(&mut app, 2.);
    at(&mut app, 2.);
    assert!(app.world().resource::<Fvr04ProductionCreatureFollowResource>().enabled);
    for b in [MouseButton::Right, MouseButton::Middle] {
        button(&mut app, b, ButtonState::Pressed);
        at(&mut app, 100.);
        let hud = app.world_mut().spawn(UiPointer::Hovered).id();
        at(&mut app, 400.);
        app.world_mut().despawn(hud);
        at(&mut app, 700.);
        at(&mut app, 710.);
        button(&mut app, b, ButtonState::Released);
        at(&mut app, 710.);
        assert_eq!(*app.world().get::<Transform>(cam).unwrap(), initial);
    }
    // A right click used to drop a pinned object already cleared held in Update.
    app.world_mut().resource_mut::<god_hand::HandInteraction>().right_claimed = true;
    button(&mut app, MouseButton::Right, ButtonState::Pressed);
    at(&mut app, 710.);
    app.world_mut().resource_mut::<god_hand::HandInteraction>().right_claimed = false;
    at(&mut app, 910.);
    button(&mut app, MouseButton::Right, ButtonState::Released);
    at(&mut app, 930.);
    assert_eq!(*app.world().get::<Transform>(cam).unwrap(), initial);
    // Entering the edge intentionally still pans, and the next turn can
    // receive its entire motion on button-up.
    at(&mut app, 1278.);
    assert!(!app.world().resource::<Fvr04ProductionCreatureFollowResource>().enabled);
    assert_ne!(app.world().get::<Transform>(cam).unwrap().translation, initial.translation);
    button(&mut app, MouseButton::Right, ButtonState::Pressed);
    at(&mut app, 700.);
    button(&mut app, MouseButton::Right, ButtonState::Released);
    at(&mut app, 790.);
    assert_ne!(app.world().get::<Transform>(cam).unwrap().rotation, initial.rotation);
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
fn shaper_orbit_after_path_lift_in_the_same_update_turns_through_release() {
    use bevy::{
        input::{mouse::MouseButtonInput, ButtonState},
        window::WindowEvent,
    };
    let mut app = shaper::input_tests::path_app(92., true);
    app.init_resource::<Time>()
        .insert_resource(camera_scene(ProductionFrontendProfileId::Balanced1080p))
        .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
        .add_systems(PostUpdate, camera_navigation::pan_camera);
    let w = app.world_mut();
    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
    let camera = w.query_filtered::<Entity, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let pose = Transform::from_xyz(92., 32., 215.).looking_at(Vec3::new(92., 0., 195.), Vec3::Y);
    w.entity_mut(camera).insert(pose);
    let edge = |w: &mut World, button, state: ButtonState| {
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        if state.is_pressed() {
            mouse.press(button);
        } else {
            mouse.release(button);
        }
        w.write_message(WindowEvent::MouseButtonInput(MouseButtonInput { window, button, state }));
    };
    edge(w, MouseButton::Left, ButtonState::Pressed);
    app.update();
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    edge(w, MouseButton::Left, ButtonState::Released);
    edge(w, MouseButton::Right, ButtonState::Pressed);
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<shaper::Tray>().active());
    assert_eq!(w.get::<Transform>(camera), Some(&pose));
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    w.get_mut::<Window>(window).unwrap().set_cursor_position(Some(Vec2::new(720., 360.)));
    edge(w, MouseButton::Right, ButtonState::Released);
    app.update();
    assert_ne!(app.world().get::<Transform>(camera).unwrap().rotation, pose.rotation);
    assert!(app.world().resource::<shaper::Tray>().active());
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
fn shaper_orbit_uses_the_world_pivot_across_worker_frames_and_stops_at_the_hud() {
    let mut app = shaper::input_tests::path_app(92., true);
    app.init_resource::<Time>()
        .insert_resource(camera_scene(ProductionFrontendProfileId::Balanced1080p))
        .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
        .add_systems(PostUpdate, camera_navigation::pan_camera);
    let w = app.world_mut();
    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
    let camera = w.query_filtered::<Entity, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let pose = Transform::from_xyz(92., 32., 215.).looking_at(Vec3::new(92., 0., 195.), Vec3::Y);
    w.entity_mut(camera).insert(pose);
    let focus = focus_on_surface(&pose, w.resource::<creature_grounding::SelectedTerrain>().0.surface());
    let cursor = |w: &mut World, p| w.get_mut::<Window>(window).unwrap().set_cursor_position(Some(p));
    let start = Vec2::new(640., 360.);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
    app.update();
    let w = app.world_mut();
    // The desktop worker can skip Update between button edges.
    cursor(w, start + Vec2::X * 3.);
    w.run_schedule(PostUpdate);
    assert_eq!(w.get::<Transform>(camera), Some(&pose));
    cursor(w, start + Vec2::X * 80.);
    w.run_schedule(PostUpdate);
    let turned = *w.get::<Transform>(camera).unwrap();
    assert_ne!(turned.rotation, pose.rotation);
    assert!((turned.translation.distance(focus) - pose.translation.distance(focus)).abs() < 0.001);
    assert!(turned.forward().dot((focus - turned.translation).normalize()) > 0.999);
    cursor(w, Vec2::new(640., 600.));
    w.run_schedule(PostUpdate);
    cursor(w, start);
    w.run_schedule(PostUpdate);
    w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
    app.update();
    assert_eq!(app.world().get::<Transform>(camera), Some(&turned));
    assert!(app.world().resource::<shaper::Tray>().active());

    // A new press can receive its entire delta on the release frame.
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
    app.update();
    cursor(app.world_mut(), start - Vec2::X * 80.);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
    app.update();
    let restored = app.world().get::<Transform>(camera).unwrap();
    assert!(restored.rotation.angle_between(pose.rotation) < 0.002);
    assert!(app.world().resource::<shaper::Tray>().active());
}

#[test]
fn placing_a_gift_keeps_the_recipient_selected_through_obstacles_and_setdown() {
    let tile = VoxelTileCoord::new(98, 183);
    let ground = StableVoxelObjectRef {
        kind: StableVoxelRefKind::Tile,
        stable_id: None,
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    };
    let creature =
        |id| StableVoxelObjectRef { kind: StableVoxelRefKind::Creature, stable_id: Some(WorldEntityId(id)), ..ground };
    let recipient = creature(1);
    let mut selection = Fvr03ProductionVoxelSelectionResource { selected: Some(recipient), hovered: None };
    let mut hand = god_hand::HandInteraction::default();
    hand.ground = Some(Vec3::ZERO);
    hand.held = Some(WorldEntityId(1527));
    let down = Some(Vec2::new(615., 428.));
    for target in [creature(2), ground] {
        apply_fvr03_pointer_sample(&mut selection, &mut hand, Some(target), down);
        assert_eq!(selection.hovered, Some(target));
        assert_eq!(selection.selected, Some(recipient));
    }
    hand.held = None;
    assert!(hand.drag_ground(Some(Vec2::ZERO)).is_none(), "dropping must not start a pan");
    hand.leading = recipient.stable_id;
    apply_fvr03_pointer_sample(&mut selection, &mut hand, Some(ground), down);
    assert_eq!(selection.selected, Some(recipient));
    hand.leading = None;
    apply_fvr03_pointer_sample(&mut selection, &mut hand, Some(creature(2)), down);
    assert_eq!(selection.selected, Some(creature(2)));
}

#[cfg(feature = "gpu-runtime")]
fn portrait_press(start: Vec2) -> (App, Entity, WorldEntityId, WorldEntityId) {
    portrait_button(start, MouseButton::Left, None, false)
}

#[cfg(feature = "gpu-runtime")]
fn portrait_button(
    start: Vec2,
    button: MouseButton,
    end: Option<Vec2>,
    tap: bool,
) -> (App, Entity, WorldEntityId, WorldEntityId) {
    use bevy::camera::{CameraProjection, ComputedCameraValues, RenderTargetInfo};
    use bevy::window::WindowEvent;

    let world = alife_world::HeadlessScenarioBuilder::new(17)
        .agent("pressed", OrganismId(1), Vec3f::ZERO)
        .agent("end", OrganismId(2), Vec3f::new(1.5, 0., 0.))
        .build()
        .unwrap();
    let mut app = App::new();
    app.add_message::<WindowEvent>()
        .init_resource::<Time<bevy::time::Real>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<god_hand::HandInteraction>()
        .insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap())
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 0.))
        .insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.)))
        .insert_resource(camera_scene(ProductionFrontendProfileId::MinimumSettings30x30))
        .insert_resource(Fvr03ProductionVoxelSelectionResource { selected: None, hovered: None })
        .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
        .add_systems(Update, (handle_fvr03_mouse_selection, god_hand::input.run_if(orchard::ordinary_hand)).chain());
    let w = app.world_mut();
    let lens = PerspectiveProjection { fov: std::f32::consts::FRAC_PI_2, aspect_ratio: 2., ..default() };
    let pose = GlobalTransform::from(Transform::from_xyz(0., 1.35, 3.));
    let camera = Camera {
        computed: ComputedCameraValues {
            target_info: Some(RenderTargetInfo { physical_size: UVec2::new(800, 400), scale_factor: 1. }),
            clip_from_view: lens.get_clip_from_view(),
            ..default()
        },
        ..default()
    };
    let end = end.unwrap_or_else(|| camera.world_to_viewport(&pose, Vec3::new(1.5, 1.35, 0.)).unwrap());
    w.spawn((
        camera,
        pose,
        Projection::Perspective(lens),
        Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
    ));
    let mut win = Window { focused: true, resolution: (800, 400).into(), ..default() };
    win.set_cursor_position(Some(end));
    let window = w.spawn((win, PrimaryWindow)).id();
    w.write_message(WindowEvent::MouseButtonInput(bevy::input::mouse::MouseButtonInput {
        button,
        state: bevy::input::ButtonState::Pressed,
        window,
    }));
    w.resource_mut::<ButtonInput<MouseButton>>().press(button);
    if tap {
        w.write_message(WindowEvent::MouseButtonInput(bevy::input::mouse::MouseButtonInput {
            button,
            state: bevy::input::ButtonState::Released,
            window,
        }));
        w.resource_mut::<ButtonInput<MouseButton>>().release(button);
    }
    w.write_message(WindowEvent::CursorMoved(bevy::window::CursorMoved {
        position: end,
        delta: Some(end - start),
        window,
    }));
    w.resource_mut::<god_hand::HandInteraction>().ground = Some(Vec3::ZERO);
    (app, window, world.entity_id("pressed").unwrap(), world.entity_id("end").unwrap())
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn right_drag_owns_the_pressed_head_or_ground_and_aims_at_the_endpoint() {
    use bevy::ecs::system::RunSystemOnce;
    let head = Vec2::new(400., 200.);
    // From (0, 1.35, 3) this ray hits (0.75, 0, 0.75) on the test patch.
    let ground = Vec2::new(466.66666, 320.);
    for end in [None, Some(ground)] {
        let (mut app, _, pressed, _) = portrait_button(head, MouseButton::Right, end, false);
        let w = app.world_mut();
        w.run_system_once(handle_fvr03_mouse_selection).unwrap();
        let selection = w.resource::<Fvr03ProductionVoxelSelectionResource>();
        assert_eq!(selection.hovered.unwrap().stable_id, Some(pressed));
        assert_eq!(selection.selected, None);
        let hand = w.resource::<god_hand::HandInteraction>();
        assert!(hand.right_claimed);
        let press = hand.right_press.unwrap();
        assert!(press.origin.distance(head) < 0.001 && !press.lift);
        if end.is_some() {
            assert!(hand.ground.unwrap().distance(Vec3::new(0.75, 0., 0.75)) < 0.01);
        } else {
            assert_eq!(hand.ground, None);
        }
    }
    let (mut app, _, _, _) = portrait_button(ground, MouseButton::Right, None, false);
    app.update();
    let selection = app.world().resource::<Fvr03ProductionVoxelSelectionResource>();
    assert_eq!(selection.hovered.unwrap().kind, StableVoxelRefKind::Tile);
    assert!(!app.world().resource::<god_hand::HandInteraction>().right_claimed);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn right_button_uses_shift_at_press_and_expires_without_a_runtime() {
    use bevy::ecs::system::RunSystemOnce;
    use bevy::input::{
        keyboard::{Key, KeyboardInput, NativeKey},
        ButtonState,
    };
    use bevy::window::WindowEvent;
    let origin = Vec2::new(400., 200.);
    for (key_code, state, tap, lift) in [
        (KeyCode::ShiftRight, ButtonState::Released, true, true),
        (KeyCode::ShiftLeft, ButtonState::Released, false, true),
        (KeyCode::ShiftLeft, ButtonState::Pressed, false, false),
        (KeyCode::ShiftRight, ButtonState::Pressed, true, false),
    ] {
        let (mut app, window, pressed, _) = portrait_button(origin, MouseButton::Right, None, tap);
        let w = app.world_mut();
        if state.is_pressed() {
            w.resource_mut::<ButtonInput<KeyCode>>().press(key_code);
        }
        w.write_message(WindowEvent::KeyboardInput(KeyboardInput {
            key_code,
            logical_key: Key::Unidentified(NativeKey::Unidentified),
            state,
            text: None,
            repeat: false,
            window,
        }));
        w.run_system_once(handle_fvr03_mouse_selection).unwrap();
        assert_eq!(w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.unwrap().stable_id, Some(pressed));
        let press = w.resource::<god_hand::HandInteraction>().right_press;
        if tap && !lift {
            assert_eq!(press, None, "released plain click must not start leading");
        } else {
            let press = press.unwrap();
            assert_eq!(press.lift, lift);
            assert_eq!(press.origin, origin);
            assert_eq!(press.at == origin, tap, "motion after button-up cannot turn a tap into a drop");
        }
        w.run_system_once(god_hand::input).unwrap();
        let hand = w.resource::<god_hand::HandInteraction>();
        assert!(hand.right_press.is_none() && hand.held.is_none() && hand.leading.is_none());
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn right_drag_cannot_pick_a_head_behind_a_control_after_leaving_it() {
    use bevy::prelude::InheritedVisibility;
    use bevy::ui::{ComputedNode, UiGlobalTransform};

    let head = Vec2::new(400., 200.);
    for visible in [InheritedVisibility::VISIBLE, InheritedVisibility::HIDDEN] {
        let (mut app, _, pressed, _) = portrait_button(head, MouseButton::Right, None, false);
        app.world_mut().spawn((
            UiPointer::None,
            ComputedNode { size: Vec2::splat(40.), ..default() },
            UiGlobalTransform::from_translation(head),
            visible,
        ));
        app.update();
        let hover = app.world().resource::<Fvr03ProductionVoxelSelectionResource>().hovered;
        assert_eq!(hover.and_then(|s| s.stable_id), (!visible.get()).then_some(pressed));
        assert!(app.world().resource::<god_hand::HandInteraction>().right_claimed);
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn left_press_leaving_a_control_cannot_select_rub_or_pan_through_it() {
    use bevy::prelude::InheritedVisibility;
    use bevy::ui::{CalculatedClip, ComputedNode, UiGlobalTransform};

    let head = Vec2::new(400., 200.);
    let ground = Vec2::new(466.66666, 320.);
    for start in [head, ground] {
        for clipped in [false, true] {
            let (mut app, window, pressed, _) = portrait_press(start);
            app.world_mut().spawn((
                UiPointer::None,
                ComputedNode { size: Vec2::splat(40.), ..default() },
                UiGlobalTransform::from_translation(start),
                InheritedVisibility::VISIBLE,
                if clipped { CalculatedClip::FullyClipped } else { default() },
            ));
            app.update();
            let w = app.world_mut();
            let end = w.get::<Window>(window).unwrap().cursor_position();
            let selection = w.resource::<Fvr03ProductionVoxelSelectionResource>();
            assert_eq!(selection.hovered.is_some(), clipped);
            let creature = (clipped && start == head).then_some(pressed);
            assert_eq!(selection.selected.and_then(|s| s.stable_id), creature);
            let mut hand = w.resource_mut::<god_hand::HandInteraction>();
            assert_eq!(hand.rub_origin().map(|(id, _)| id), creature);
            assert_eq!(hand.drag_ground(end).is_some(), clipped && start == ground);
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn right_press_cannot_retarget_from_outside_or_through_ui() {
    for start in [Vec2::new(810., 200.), Vec2::new(400., 200.)] {
        let (mut app, _, _, _) = portrait_button(start, MouseButton::Right, None, false);
        if start.x == 400. {
            app.world_mut().spawn(UiPointer::Pressed);
        }
        app.update();
        assert_eq!(app.world().resource::<Fvr03ProductionVoxelSelectionResource>().hovered, None);
        assert!(app.world().resource::<god_hand::HandInteraction>().right_claimed);
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn portrait_press_keeps_the_first_head_and_stroke_origin_without_ground() {
    let start = Vec2::new(400., 200.);
    let (mut app, _, pressed, end) = portrait_press(start);
    app.update();
    let hand = app.world().resource::<god_hand::HandInteraction>();
    assert_eq!(hand.rub_origin(), Some((pressed, start.x)));
    assert_eq!(hand.ground, None);
    let selection = app.world().resource::<Fvr03ProductionVoxelSelectionResource>();
    assert_eq!(selection.selected.unwrap().stable_id, Some(pressed));
    assert_eq!(selection.hovered, selection.selected);
    assert_eq!(app.world().resource::<Fvr04ProductionCreatureFollowResource>().target_stable_id, Some(pressed));

    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    app.update();
    let selection = app.world().resource::<Fvr03ProductionVoxelSelectionResource>();
    assert_eq!(selection.hovered.unwrap().stable_id, Some(end));
    assert_eq!(selection.selected.unwrap().stable_id, Some(pressed));
    assert!(app.world().resource::<god_hand::HandInteraction>().ground.is_none());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn portrait_press_cannot_reenter_through_a_blocked_or_missed_ray() {
    for case in ["outside", "sky", "ui", "speech", "focus", "garden", "held", "review"] {
        let x = match case {
            "outside" => 810.,
            "sky" => 200.,
            _ => 400.,
        };
        let (mut app, window, pressed, _) = portrait_press(Vec2::new(x, 200.));
        let w = app.world_mut();
        match case {
            "ui" => {
                w.spawn(UiPointer::Pressed);
            }
            "speech" => {
                let mut conversation = ProductionConversationLineageUiState::default();
                conversation.open_player_speech_input();
                w.insert_resource(conversation);
            }
            "focus" => w.get_mut::<Window>(window).unwrap().focused = false,
            "garden" => {
                w.init_resource::<care_dock::State>();
                w.resource_mut::<care_dock::State>().garden_armed = true;
            }
            "held" => w.resource_mut::<god_hand::HandInteraction>().held = Some(pressed),
            "review" => w.insert_resource(graphics_capture::ReviewPointer(Vec2::splat(0.5))),
            _ => {}
        }
        app.update();
        let selection = app.world().resource::<Fvr03ProductionVoxelSelectionResource>();
        assert_eq!(selection.hovered, None, "{case}");
        assert_eq!(selection.selected, None, "{case}");
        let hand = app.world().resource::<god_hand::HandInteraction>();
        assert_eq!(hand.rub_origin(), None, "{case}");
        assert_eq!(hand.ground, None, "{case}");
    }
}

#[test]
fn left_drag_grips_only_ground_and_releases_without_selecting_the_tile() {
    use god_hand::HandInteraction;
    let mut app = App::new();
    let tile = VoxelTileCoord::new(0, 0);
    let ground = StableVoxelObjectRef {
        kind: StableVoxelRefKind::Tile,
        stable_id: None,
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    };
    let creature =
        StableVoxelObjectRef { kind: StableVoxelRefKind::Creature, stable_id: Some(WorldEntityId(3)), ..ground };
    let start = Vec2::new(320.0, 240.0);
    let mut window = Window { focused: true, ..default() };
    window.set_cursor_position(Some(start));
    let height = window.height();
    let win = app.world_mut().spawn((window, PrimaryWindow)).id();
    let origin = Vec3::new(0.5, 40., 0.5);
    let cam = spawn_camera(&mut app, down_camera(origin), orthographic(20.));
    app.init_resource::<Time>()
        .init_resource::<Time<bevy::time::Real>>()
        .init_resource::<HandInteraction>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 1.0))
        .insert_resource(camera_scene(ProductionFrontendProfileId::MinimumSettings30x30))
        .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: creature.stable_id })
        .insert_resource(Fvr03ProductionVoxelSelectionResource { selected: Some(creature), hovered: Some(ground) })
        .add_systems(Update, (god_hand::input, camera_navigation::pan_camera).chain());
    {
        let mut hand = app.world_mut().resource_mut::<HandInteraction>();
        assert!(!hand.begin_ground_drag(ground, start));
        hand.ground = Some(Vec3::ZERO);
        assert!(!hand.begin_ground_drag(creature, start));
        hand.held = creature.stable_id;
        assert!(!hand.begin_ground_drag(ground, start));
        hand.held = None;
        assert!(hand.begin_ground_drag(ground, start));
    }
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    let move_cursor = |app: &mut App, dx| {
        app.world_mut().get_mut::<Window>(win).unwrap().set_cursor_position(Some(start + Vec2::X * dx));
        app.update();
    };
    move_cursor(&mut app, 2.0);
    assert_eq!(app.world().get::<Transform>(cam).unwrap().translation, origin);
    assert!(app.world().resource::<Fvr04ProductionCreatureFollowResource>().enabled);
    move_cursor(&mut app, 60.0);
    let moved = app.world().get::<Transform>(cam).unwrap().translation;
    assert!(((moved - origin).length() - 60.0 * 20.0 / height).abs() < 1e-4);
    assert!(!app.world().resource::<Fvr04ProductionCreatureFollowResource>().enabled);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    move_cursor(&mut app, 110.0);
    let released = app.world().get::<Transform>(cam).unwrap().translation;
    assert!(((released - origin).length() - 110.0 * 20.0 / height).abs() < 1e-4);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    move_cursor(&mut app, 150.0);
    assert_eq!(app.world().get::<Transform>(cam).unwrap().translation, released);
    assert_eq!(app.world().resource::<Fvr03ProductionVoxelSelectionResource>().selected, Some(creature));

    // On a busy frame the press, movement and release can arrive together.
    let end = start + Vec2::X * 150.0;
    let events = [
        bevy::window::WindowEvent::MouseButtonInput(bevy::input::mouse::MouseButtonInput {
            button: MouseButton::Left,
            state: bevy::input::ButtonState::Pressed,
            window: win,
        }),
        bevy::window::WindowEvent::CursorMoved(bevy::window::CursorMoved {
            position: end,
            delta: Some(end - start),
            window: win,
        }),
    ];
    let press = super::super::left_press_position(events.iter(), win).unwrap();
    assert_eq!(press, start);
    let w = app.world_mut();
    assert!(w.resource_mut::<HandInteraction>().begin_ground_drag(ground, press));
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    app.update();
    let fast = app.world().get::<Transform>(cam).unwrap().translation;
    assert!(((fast - released).length() - 150.0 * 20.0 / height).abs() < 1e-4);
    assert_eq!(app.world().resource::<Fvr03ProductionVoxelSelectionResource>().selected, Some(creature));

    // A subsequent stationary click still selects its tile.
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    let cursor = w.get::<Window>(win).unwrap().cursor_position().unwrap();
    assert!(w.resource_mut::<HandInteraction>().begin_ground_drag(ground, cursor));
    app.update();
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    app.update();
    assert_eq!(app.world().resource::<Fvr03ProductionVoxelSelectionResource>().selected, Some(ground));
}

#[test]
fn map_travel_yields_to_camera_commands_and_never_replays_after_release() {
    use camera_navigation::{pan_camera, yield_map_to_focus, zoom_camera};
    use menu::island_map::{glide, Glide};
    use settings_runtime::GamepadWorldInput;
    #[derive(Clone, Copy, Debug)]
    enum Cmd {
        Key,
        Stick,
        Drag,
        Wheel,
        Reset,
        Orbit,
        Follow,
        PickUp,
    }
    for cmd in [Cmd::Key, Cmd::Stick, Cmd::Drag, Cmd::Wheel, Cmd::Reset, Cmd::Orbit, Cmd::Follow, Cmd::PickUp] {
        let mut app = App::new();
        let mut time = Time::<()>::default();
        time.advance_by(std::time::Duration::from_millis(50));
        app.insert_resource(time)
            .insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.)))
            .insert_resource(Glide::test_trip(Vec3::new(0.5, 0., 40.)))
            .insert_resource(camera_scene(ProductionFrontendProfileId::MinimumSettings30x30))
            .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<GamepadWorldInput>()
            .add_message::<MouseWheel>()
            .add_systems(
                Update,
                (zoom_camera, handle_fvr03_camera_mode_input, pan_camera, yield_map_to_focus, glide).chain(),
            );
        let cam = spawn_camera(&mut app, down_camera(Vec3::new(0.5, 40., 0.5)), orthographic(20.));
        let mut win_cfg = Window { focused: true, ..default() };
        win_cfg.set_cursor_position(Some(Vec2::new(300., 200.)));
        let win = app.world_mut().spawn((win_cfg, PrimaryWindow)).id();
        if matches!(cmd, Cmd::Drag) {
            app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Middle);
        }
        app.update();
        let before = app.world().get::<Transform>(cam).unwrap().translation;
        assert!(before.z > 0.5);
        let w = app.world_mut();
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        match cmd {
            Cmd::Key => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ArrowRight),
            Cmd::Stick => w.resource_mut::<GamepadWorldInput>().pan = Vec2::X,
            Cmd::Drag => w.get_mut::<Window>(win).unwrap().set_cursor_position(Some(Vec2::new(350., 200.))),
            Cmd::Wheel => {
                w.write_message(MouseWheel {
                    phase: bevy::input::touch::TouchPhase::Moved,
                    unit: MouseScrollUnit::Line,
                    x: 0.,
                    y: 1.,
                    window: win,
                });
            }
            Cmd::Reset => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyR),
            Cmd::Orbit => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyO),
            Cmd::Follow => w.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = true,
            Cmd::PickUp => w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left),
        }
        app.update();
        let stopped = app.world().get::<Transform>(cam).unwrap().translation;
        if matches!(cmd, Cmd::Key | Cmd::Stick | Cmd::Drag) {
            assert_ne!(stopped.x, before.x, "{cmd:?}");
        }
        if matches!(cmd, Cmd::Follow | Cmd::PickUp | Cmd::Wheel) {
            assert_eq!(stopped, before, "{cmd:?}");
        }
        let w = app.world_mut();
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.resource_mut::<GamepadWorldInput>().pan = Vec2::ZERO;
        w.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
        app.update();
        assert_eq!(app.world().get::<Transform>(cam).unwrap().translation, stopped, "{cmd:?}");
    }
}
