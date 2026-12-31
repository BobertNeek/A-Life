//! CPU/ECS camera-clamp checks, without renderer, window, or GPU plugins.
use super::*;
use bevy::ecs::change_detection::Tick;
use bevy::input::mouse::MouseWheel;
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

fn fixture(active: bool) -> App {
    let mut app = App::new();
    app.add_systems(Update, constrain_camera);
    if active {
        app.insert_resource(creature_grounding::SelectedTerrain(flat_terrain(0.0)));
    }
    app
}

fn spawn_camera(app: &mut App, tf: Transform, proj: Projection) -> Entity {
    app.world_mut().spawn((VoxelCamera { mode: VoxelCameraMode::OrthographicIsometric }, tf, proj)).id()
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
fn send_wheel(w: &mut World, window: Entity, y: f32) {
    w.write_message(crate::tests::wheel_msg(window, y));
}

fn camera_scene(profile_id: FrontendProfileId) -> VoxelScene {
    VoxelScene {
        schema: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
        snapshot_schema: "CPU camera fixture".into(),
        profile_id,
        population: 1,
        uses_internal_voxel_terrain_mesh: false,
        visible_chunk_count: 0,
        resident_chunk_count: 0,
        tile_mesh_count: 0,
        creature_render_count: 0,
        selection_ref_count: 0,
        estimated_resident_bytes: 0,
        material_counts: BTreeMap::new(),
        visible_tiles: BTreeSet::new(),
        visible_chunks: BTreeSet::new(),
        tile_heights: BTreeMap::new(),
        creature_refs_by_tile: BTreeMap::new(),
    }
}

#[test]
fn playing_a_new_island_frames_the_nursery_but_preserves_distance_presets_and_orbit() {
    for (extent, height) in [(9.8, 9.8), (17.2, 14.), (30., 14.), (40., 14.)] {
        for scale in [0.70, 1.0, 1.45] {
            let mut lens = orthographic(extent);
            if let Projection::Orthographic(p) = &mut lens {
                p.scale = scale;
            }
            camera_navigation::frame_nursery(&mut lens);
            assert!((view_height(&lens) - height * scale).abs() < 1e-4);
        }
    }
    let mut lens = Projection::Perspective(PerspectiveProjection { fov: 0.81, ..default() });
    camera_navigation::frame_nursery(&mut lens);
    assert!(matches!(lens, Projection::Perspective(p) if p.fov == 0.81));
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
    for profile in FrontendProfileId::all() {
        for terrain_bound in [false, true] {
            let extent = production_camera_extent(*profile);
            let mut app = fixture(terrain_bound);
            app.init_resource::<ButtonInput<KeyCode>>()
                .add_message::<MouseWheel>()
                .insert_resource(camera_scene(*profile))
                .add_systems(
                    Update,
                    camera_view_input_systems().in_set(PresentationSet::Input).before(constrain_camera),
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
                    app.world().get::<VoxelCamera>(cam).unwrap().mode,
                    if key == KeyCode::KeyO { VoxelCameraMode::Orbit } else { VoxelCameraMode::OrthographicIsometric }
                );
            }
            for wheel in [-1.0, 1.0] {
                set_ortho_scale(app.world_mut(), cam, if wheel < 0.0 { far } else { near });
                let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                keys.reset_all();
                keys.press(KeyCode::KeyR);
                send_wheel(app.world_mut(), win, wheel);
                app.update();
                assert_eq!(ortho_scale(app.world(), cam), 1.0);
                app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
                app.update();
                assert_eq!(ortho_scale(app.world(), cam), 1.0);
            }
            for key in [None, Some(KeyCode::KeyI), Some(KeyCode::KeyO)] {
                if let Some(k) = key {
                    set_ortho_scale(app.world_mut(), cam, 1.0);
                    let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                    keys.reset_all();
                    keys.press(k);
                }
                send_wheel(app.world_mut(), win, -1.0);
                app.update();
                let s = ortho_scale(app.world(), cam);
                assert!(s > 1.0 && s < 1.2);
            }
        }
    }
    {
        use crate::production_voxel_renderer::{camera_navigation_only_between_ticks, drive_camera_between_ticks};
        let profile = FrontendProfileId::MinimumSettings30x30;
        let mut app = fixture(false);
        app.init_resource::<ButtonInput<KeyCode>>()
            .add_message::<MouseWheel>()
            .insert_resource(camera_scene(profile))
            .insert_resource(CreatureFollow { enabled: true, target_stable_id: None })
            .add_systems(Update, camera_view_input_systems().before(constrain_camera));
        let cam = spawn_camera(
            &mut app,
            down_camera(Vec3::new(1., 50., 1.)),
            orthographic(production_camera_extent(profile)),
        );
        let w = app.world_mut();
        let win = w.spawn((Window { focused: true, ..default() }, PrimaryWindow)).id();
        send_wheel(w, win, -3.);
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyR);
        assert!(camera_navigation_only_between_ticks(w));
        drive_camera_between_ticks(w);
        assert!(!w.resource::<CreatureFollow>().enabled && ortho_scale(w, cam) == 1.);
        w.resource_mut::<ButtonInput<KeyCode>>().clear();
        w.run_schedule(Update);
        assert_eq!(ortho_scale(w, cam), 1.);
    }
}

#[test]
fn left_drag_grips_only_ground_and_releases_without_selecting_the_tile() {
    use god_hand::HandInteraction;
    let mut app = App::new();
    let ground = crate::tests::obj_ref(StableVoxelRefKind::Tile, None, 0, 0);
    let creature = crate::tests::obj_ref(StableVoxelRefKind::Creature, Some(WorldEntityId(3)), 0, 0);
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
        .insert_resource(camera_scene(FrontendProfileId::MinimumSettings30x30))
        .insert_resource(CreatureFollow { enabled: true, target_stable_id: creature.stable_id })
        .insert_resource(VoxelSelection { selected: Some(creature), hovered: Some(ground) })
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
    assert!(app.world().resource::<CreatureFollow>().enabled);
    move_cursor(&mut app, 60.0);
    let moved = app.world().get::<Transform>(cam).unwrap().translation;
    assert!(((moved - origin).length() - 60.0 * 20.0 / height).abs() < 1e-4);
    assert!(!app.world().resource::<CreatureFollow>().enabled);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    move_cursor(&mut app, 110.0);
    let released = app.world().get::<Transform>(cam).unwrap().translation;
    assert!(((released - origin).length() - 110.0 * 20.0 / height).abs() < 1e-4);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    move_cursor(&mut app, 150.0);
    assert_eq!(app.world().get::<Transform>(cam).unwrap().translation, released);
    assert_eq!(app.world().resource::<VoxelSelection>().selected, Some(creature));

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
    assert_eq!(app.world().resource::<VoxelSelection>().selected, Some(creature));

    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    let cursor = w.get::<Window>(win).unwrap().cursor_position().unwrap();
    assert!(w.resource_mut::<HandInteraction>().begin_ground_drag(ground, cursor));
    app.update();
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    app.update();
    assert_eq!(app.world().resource::<VoxelSelection>().selected, Some(ground));
}
