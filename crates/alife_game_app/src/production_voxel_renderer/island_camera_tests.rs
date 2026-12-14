//! CPU/ECS camera-clamp checks, without renderer, window, or GPU plugins.
use super::*;
use bevy::ecs::change_detection::Tick;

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

fn down_camera(position: Vec3) -> Transform {
    Transform::from_translation(position).looking_at(position - Vec3::Y, Vec3::Z)
}

fn orthographic(height: f32) -> Projection {
    Projection::Orthographic(OrthographicProjection {
        near: 0.1,
        far: 10000.0,
        scaling_mode: bevy::camera::ScalingMode::FixedVertical {
            viewport_height: height,
        },
        ..OrthographicProjection::default_3d()
    })
}

fn fixture(active: bool) -> App {
    let mut app = App::new();
    app.add_systems(Update, constrain_camera);
    if active {
        app.insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.0)));
    }
    app
}

fn spawn_camera(app: &mut App, transform: Transform, projection: Projection) -> Entity {
    app.world_mut()
        .spawn((
            Fvr03ProductionVoxelCamera {
                mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
            },
            transform,
            projection,
        ))
        .id()
}

fn changed_tick<T: Component>(app: &App, entity: Entity) -> Tick {
    app.world()
        .entity(entity)
        .get_ref::<T>()
        .unwrap()
        .last_changed()
}

fn transform_bits(transform: &Transform) -> ([u32; 3], [u32; 4], [u32; 3]) {
    (
        transform.translation.to_array().map(f32::to_bits),
        transform.rotation.to_array().map(f32::to_bits),
        transform.scale.to_array().map(f32::to_bits),
    )
}

fn expected_camera(app: &App, entity: Entity) -> Transform {
    let mut expected = *app.world().get::<Transform>(entity).unwrap();
    let height = view_height(app.world().get::<Projection>(entity).unwrap());
    let selected = app
        .world()
        .resource::<creature_grounding::SelectedTerrain>();
    // The production clamp helper is unchanged from the source baseline.
    constrain_to_surface(&mut expected, height, selected.0.surface());
    expected
}

// The key handler reads only the profile; other scene metadata is inert.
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
fn field_camera_allows_a_low_lens_but_clears_water_and_uphill_corners() {
    let pose = Transform::from_xyz(0., 0.58, 0.);
    let lens = PerspectiveProjection {
        near: 0.12,
        fov: 1.1,
        aspect_ratio: 16. / 9.,
        ..default()
    };
    assert!(field_camera_floor(&pose, &lens, |_| 0.) < pose.translation.y);
    assert!(field_camera_floor(&pose, &lens, |_| 2.) >= 2.42);
    let bank = |at: Vec2| (at.x * 3. - at.y * 4.).max(0.);
    let floor = field_camera_floor(&pose, &lens, bank);
    let drop = lens.near * (0.5 * lens.fov).tan();
    assert!(floor > bank(Vec2::new(drop * lens.aspect_ratio, -lens.near)) + drop);

    let mut app = fixture(false);
    let island = alife_world::island_v2_terrain();
    let bed = island.surface().height(99.25, 188.).unwrap();
    app.insert_resource(creature_grounding::SelectedTerrain(island));
    let low = spawn_camera(
        &mut app,
        Transform::from_xyz(99.25, bed + 0.81, 188.),
        Projection::Perspective(lens.clone()),
    );
    let buried = spawn_camera(
        &mut app,
        Transform::from_xyz(99.25, bed - 0.02, 188.),
        Projection::Perspective(lens),
    );
    app.update();
    assert_eq!(
        app.world().get::<Transform>(low).unwrap().translation.y,
        bed + 0.81
    );
    assert!(app.world().get::<Transform>(buried).unwrap().translation.y >= bed + 0.42);
}

#[test]
fn reset_view_restores_default_zoom_but_mode_switches_preserve_it() {
    for profile in ProductionFrontendProfileId::all() {
        for terrain_bound in [false, true] {
            let extent = production_camera_extent(*profile);
            let mut app = fixture(terrain_bound);
            app.init_resource::<ButtonInput<KeyCode>>()
                .insert_resource(camera_scene(*profile))
                .add_systems(
                    Update,
                    handle_fvr03_camera_mode_input.before(constrain_camera),
                );
            let camera = spawn_camera(
                &mut app,
                down_camera(Vec3::new(0.5, 300.0, 0.5)),
                orthographic(extent),
            );
            let (near, far) = if terrain_bound {
                (9.8 / extent, 1600.0 / extent)
            } else {
                (0.35, 3.5)
            };
            for (key, zoom, expected) in [
                (KeyCode::KeyO, near, near),
                (KeyCode::KeyI, far, far),
                (KeyCode::KeyR, far, 1.0),
                (KeyCode::KeyR, near, 1.0),
                (KeyCode::KeyR, 1.0, 1.0),
            ] {
                let mut projection = app.world_mut().get_mut::<Projection>(camera).unwrap();
                let Projection::Orthographic(projection) = &mut *projection else {
                    unreachable!()
                };
                projection.scale = zoom;
                let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                keys.reset_all();
                keys.press(key);
                app.update();
                let Projection::Orthographic(projection) =
                    app.world().get::<Projection>(camera).unwrap()
                else {
                    unreachable!()
                };
                assert_eq!(
                    projection.scale, expected,
                    "{profile:?} terrain={terrain_bound} {key:?} after zoom {zoom}"
                );
                assert_eq!(
                    app.world()
                        .get::<Fvr03ProductionVoxelCamera>(camera)
                        .unwrap()
                        .mode,
                    if key == KeyCode::KeyO {
                        Fvr03ProductionVoxelCameraMode::Orbit
                    } else {
                        Fvr03ProductionVoxelCameraMode::OrthographicIsometric
                    }
                );
            }
        }
    }
}

#[test]
fn map_travel_yields_to_camera_commands_and_never_replays_after_release() {
    use bevy::{
        input::mouse::{MouseScrollUnit, MouseWheel},
        window::PrimaryWindow,
    };
    use camera_navigation::{pan_camera, yield_map_to_focus, zoom_camera};
    use menu::island_map::{glide, Glide};
    use settings_runtime::GamepadWorldInput;

    #[derive(Clone, Copy, Debug)]
    enum CameraCommand {
        Key,
        Stick,
        Drag,
        Wheel,
        Reset,
        Orbit,
        Follow,
    }
    use CameraCommand::*;
    for command in [Key, Stick, Drag, Wheel, Reset, Orbit, Follow] {
        let mut app = App::new();
        let mut time = Time::<()>::default();
        time.advance_by(std::time::Duration::from_millis(50));
        app.insert_resource(time)
            .insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.)))
            .insert_resource(Glide::test_trip(Vec3::new(0.5, 0., 40.)))
            .insert_resource(camera_scene(
                ProductionFrontendProfileId::MinimumSettings30x30,
            ))
            .insert_resource(Fvr04ProductionCreatureFollowResource {
                enabled: false,
                target_stable_id: None,
            })
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<GamepadWorldInput>()
            .add_message::<MouseWheel>()
            .add_systems(
                Update,
                (
                    zoom_camera,
                    handle_fvr03_camera_mode_input,
                    pan_camera,
                    yield_map_to_focus,
                    glide,
                )
                    .chain(),
            );
        let camera = spawn_camera(
            &mut app,
            down_camera(Vec3::new(0.5, 40., 0.5)),
            orthographic(20.),
        );
        let mut window = Window {
            focused: true,
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(300., 200.)));
        let window = app.world_mut().spawn((window, PrimaryWindow)).id();
        if matches!(command, Drag) {
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Middle);
        }
        app.update();
        let w = app.world_mut();
        let before = w.get::<Transform>(camera).unwrap().translation;
        assert!(before.z > 0.5, "the trip must have started");
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        match command {
            Key => w
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::ArrowRight),
            Stick => w.resource_mut::<GamepadWorldInput>().pan = Vec2::X,
            Drag => w
                .get_mut::<Window>(window)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(350., 200.))),
            Wheel => {
                w.write_message(MouseWheel {
                    unit: MouseScrollUnit::Line,
                    x: 0.,
                    y: 1.,
                    window,
                });
            }
            Reset => w
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyR),
            Orbit => w
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyO),
            Follow => {
                w.resource_mut::<Fvr04ProductionCreatureFollowResource>()
                    .enabled = true
            }
        }
        app.update();
        let w = app.world_mut();
        let stopped = w.get::<Transform>(camera).unwrap().translation;
        if matches!(command, Key | Stick | Drag) {
            assert_ne!(stopped.x, before.x, "{command:?}");
        }
        if matches!(command, Follow | Wheel) {
            assert_eq!(stopped, before, "{command:?}");
        }
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.resource_mut::<GamepadWorldInput>().pan = Vec2::ZERO;
        w.resource_mut::<Fvr04ProductionCreatureFollowResource>()
            .enabled = false;
        app.update();
        assert_eq!(
            app.world().get::<Transform>(camera).unwrap().translation,
            stopped,
            "{command:?}"
        );
    }
}

#[test]
#[cfg(feature = "gpu-runtime")]
fn camera_reset_during_a_tick_cancels_follow_and_consumes_the_wheel_once() {
    use crate::production_voxel_renderer::{
        camera_navigation_only_between_ticks, drive_camera_between_ticks,
        Fvr04ProductionCreatureFollowResource,
    };
    use bevy::{
        input::mouse::{MouseScrollUnit, MouseWheel},
        window::PrimaryWindow,
    };
    let profile = ProductionFrontendProfileId::MinimumSettings30x30;
    let mut app = fixture(false);
    app.init_resource::<ButtonInput<KeyCode>>()
        .add_message::<MouseWheel>()
        .insert_resource(camera_scene(profile))
        .insert_resource(Fvr04ProductionCreatureFollowResource {
            enabled: true,
            target_stable_id: None,
        })
        .add_systems(Update, camera_view_input_systems().before(constrain_camera));
    let id = spawn_camera(
        &mut app,
        down_camera(Vec3::new(1., 50., 1.)),
        orthographic(production_camera_extent(profile)),
    );
    let w = app.world_mut();
    let window = w
        .spawn((
            bevy::window::Window {
                focused: true,
                ..default()
            },
            PrimaryWindow,
        ))
        .id();
    w.write_message(MouseWheel {
        unit: MouseScrollUnit::Line,
        x: 0.,
        y: -3.,
        window,
    });
    w.resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyR);
    assert!(camera_navigation_only_between_ticks(w));
    drive_camera_between_ticks(w);
    assert!(
        !w.resource::<Fvr04ProductionCreatureFollowResource>()
            .enabled
    );
    let scale = |w: &bevy::prelude::World| match w.get::<Projection>(id).unwrap() {
        Projection::Orthographic(p) => p.scale,
        _ => panic!("expected reset to orthographic"),
    };
    assert_eq!(scale(w), 1.);
    w.resource_mut::<ButtonInput<KeyCode>>().clear();
    w.run_schedule(Update);
    assert_eq!(scale(w), 1.);
}

#[test]
fn production_camera_input_reset_wins_over_wheel_without_deferring_it() {
    use bevy::{
        ecs::schedule::{LogLevel, ScheduleBuildSettings},
        input::mouse::{MouseScrollUnit, MouseWheel},
    };
    for profile in ProductionFrontendProfileId::all() {
        for terrain_bound in [false, true] {
            for wheel in [-1.0, 1.0] {
                let extent = production_camera_extent(*profile);
                let mut app = fixture(terrain_bound);
                app.init_resource::<ButtonInput<KeyCode>>()
                    .add_message::<MouseWheel>()
                    .insert_resource(camera_scene(*profile))
                    // Use production's actual camera registration, not a test-only chain.
                    .add_systems(
                        Update,
                        camera_view_input_systems()
                            .in_set(ProductionVoxelPresentationSet::Input)
                            .before(constrain_camera),
                    )
                    .edit_schedule(Update, |schedule| {
                        schedule.set_build_settings(ScheduleBuildSettings {
                            ambiguity_detection: LogLevel::Error,
                            ..Default::default()
                        });
                    });
                let window = app
                    .world_mut()
                    .spawn((
                        bevy::window::Window {
                            focused: true,
                            ..Default::default()
                        },
                        bevy::window::PrimaryWindow,
                    ))
                    .id();
                let camera = spawn_camera(
                    &mut app,
                    down_camera(Vec3::new(0.5, 300.0, 0.5)),
                    orthographic(extent),
                );
                let scale = |app: &App| {
                    let Projection::Orthographic(p) =
                        app.world().get::<Projection>(camera).unwrap()
                    else {
                        unreachable!()
                    };
                    p.scale
                };
                let initial = if terrain_bound {
                    if wheel < 0.0 {
                        1600.0 / extent
                    } else {
                        9.8 / extent
                    }
                } else if wheel < 0.0 {
                    3.5
                } else {
                    0.35
                };
                let mut projection = app.world_mut().get_mut::<Projection>(camera).unwrap();
                let Projection::Orthographic(projection) = &mut *projection else {
                    unreachable!()
                };
                projection.scale = initial;
                app.world_mut()
                    .resource_mut::<ButtonInput<KeyCode>>()
                    .press(KeyCode::KeyR);
                app.world_mut().write_message(MouseWheel {
                    unit: MouseScrollUnit::Line,
                    x: 0.0,
                    y: wheel,
                    window,
                });
                app.update();
                assert_eq!(
                    scale(&app),
                    1.0,
                    "{profile:?} terrain={terrain_bound} wheel={wheel}"
                );

                app.world_mut()
                    .resource_mut::<ButtonInput<KeyCode>>()
                    .reset_all();
                app.update();
                assert_eq!(
                    scale(&app),
                    1.0,
                    "same-frame scrolling must not be deferred"
                );

                app.world_mut().write_message(MouseWheel {
                    unit: MouseScrollUnit::Line,
                    x: 0.0,
                    y: -1.0,
                    window,
                });
                app.update();
                assert!(
                    scale(&app) > 1.0 && scale(&app) < 1.2,
                    "ordinary wheel input still zooms"
                );
                for key in [KeyCode::KeyI, KeyCode::KeyO] {
                    let mut projection = app.world_mut().get_mut::<Projection>(camera).unwrap();
                    let Projection::Orthographic(projection) = &mut *projection else {
                        unreachable!()
                    };
                    projection.scale = 1.0;
                    let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                    keys.reset_all();
                    keys.press(key);
                    app.world_mut().write_message(MouseWheel {
                        unit: MouseScrollUnit::Line,
                        x: 0.0,
                        y: -1.0,
                        window,
                    });
                    app.update();
                    assert!(
                        scale(&app) > 1.0 && scale(&app) < 1.2,
                        "view-mode changes retain wheel zoom"
                    );
                    assert_eq!(
                        app.world()
                            .get::<Fvr03ProductionVoxelCamera>(camera)
                            .unwrap()
                            .mode,
                        if key == KeyCode::KeyO {
                            Fvr03ProductionVoxelCameraMode::Orbit
                        } else {
                            Fvr03ProductionVoxelCameraMode::OrthographicIsometric
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn first_pass_clamps_all_cameras_and_only_repairs_orthographic_clips() {
    let mut app = fixture(true);
    let original = down_camera(Vec3::new(-2.0, 10.0, 2.0)).with_scale(Vec3::new(2.0, 3.0, 4.0));
    let mut ortho = orthographic(30.0);
    let Projection::Orthographic(p) = &mut ortho else {
        unreachable!();
    };
    p.near = -7.0;
    p.far = 12.0;
    p.scale = 2.0;
    p.viewport_origin = Vec2::new(0.25, 0.75);
    let perspective = PerspectiveProjection {
        near: 0.7,
        far: 1234.0,
        ..default()
    };
    let orthographic = spawn_camera(&mut app, original, ortho);
    let perspective_entity = spawn_camera(
        &mut app,
        original,
        Projection::Perspective(perspective.clone()),
    );
    let expected = [orthographic, perspective_entity].map(|entity| expected_camera(&app, entity));
    let perspective_tick = changed_tick::<Projection>(&app, perspective_entity);
    app.update();
    for (entity, expected) in [orthographic, perspective_entity].into_iter().zip(expected) {
        let actual = app.world().get::<Transform>(entity).unwrap();
        assert_eq!(transform_bits(actual), transform_bits(&expected));
        assert_eq!(actual.rotation, original.rotation);
        assert_eq!(actual.scale, original.scale);
        assert!(actual.translation.y >= 245.0);
    }
    let Projection::Orthographic(p) = app.world().get::<Projection>(orthographic).unwrap() else {
        panic!("orthographic camera");
    };
    assert_eq!((p.near, p.far), (0.1, 10000.0));
    assert_eq!(p.scale, 2.0);
    assert_eq!(p.viewport_origin, Vec2::new(0.25, 0.75));
    let Projection::Perspective(p) = app.world().get::<Projection>(perspective_entity).unwrap()
    else {
        panic!("perspective camera");
    };
    assert_eq!((p.near, p.far), (perspective.near, perspective.far));
    assert_eq!(
        changed_tick::<Projection>(&app, perspective_entity),
        perspective_tick
    );
}
