use super::*;
use bevy::{camera::primitives::Aabb, ecs::system::SystemState};

fn seedling() -> (App, Stage, Entity) {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins).init_resource::<Assets<Mesh>>().init_resource::<Assets<StandardMaterial>>();
    let w = app.world_mut();
    let mut stage = Stage::default();
    let mut village = Village::default();
    let oak = Piece { kind: "hearth_oak".into(), x: 0., z: 0., yaw: 0., scale: 1., born: 0 };
    let root = w.spawn((Transform::default(), Visibility::Inherited)).id();
    stage.nursery.project(w, root, &oak.kind, 0.);
    assert_eq!(w.get::<Visibility>(root), Some(&Visibility::Hidden));
    let shoot = w.get::<Children>(root).unwrap()[0];
    w.entity_mut(shoot).insert((InheritedVisibility::VISIBLE, ViewVisibility::default()));
    stage.roots.insert(7, (root, oak.kind.clone()));
    village.pieces.insert(7, oak);
    village.growth.insert(7, 0.);
    stage.village = Some(Arc::new(village));
    (app, stage, shoot)
}

fn low_ray(x: f32) -> Ray3d {
    Ray3d::new(Vec3::new(x, 1.5, 3.), Dir3::new(Vec3::new(0., -1., -3.)).unwrap())
}

fn front(w: &mut World, stage: &Stage, ray: Ray3d) -> Option<Hit> {
    SystemState::<Stems>::new(w).get_mut(w).unwrap().front(stage, ray, None)
}

#[test]
fn a_visible_seedling_beats_soil_beyond_root_reach_but_never_nearer_terrain() {
    let (mut app, mut stage, shoot) = seedling();
    let w = app.world_mut();
    let ray = low_ray(0.);
    let soil = ray.get_point(-ray.origin.y / ray.direction.y);
    assert!((soil.z + 1.5).abs() < 1e-5 && soil.xz().length() > ROOT_REACH);
    stage.stem = front(w, &stage, ray);
    let mut tray = Tray { open: true, tool: Tool::Grow(1), grid: true, ..default() };
    assert_eq!(stage.stem_hit(&tray, ray, Some(soil), true, false), Some((Vec3::ZERO, 0, 7)));
    assert!(stage.stem_hit(&tray, ray, Some(ray.get_point(1.)), true, false).is_none());
    assert!(stage.stem_hit(&tray, low_ray(0.2), None, false, false).is_none());
    assert!(stage.stem_hit(&tray, ray, None, true, true).is_none());
    tray.erase = true;
    assert!(stage.stem_hit(&tray, ray, None, true, false).is_none());
    tray.erase = false;
    tray.down = true;
    assert!(stage.stem_hit(&tray, ray, None, false, false).is_none());
    tray.tend_only = true;
    assert!(stage.stem_hit(&tray, ray, None, false, false).is_some());
    assert!(front(w, &stage, low_ray(0.95)).is_none());
    w.entity_mut(shoot).insert(InheritedVisibility::HIDDEN);
    assert!(front(w, &stage, ray).is_none());
}

#[test]
fn visible_shoot_uses_shift_and_cursor_at_press_then_discards_the_hit() {
    use bevy::{
        camera::{CameraProjection, ComputedCameraValues, PerspectiveProjection, RenderTargetInfo},
        input::{
            keyboard::{Key, KeyboardInput, NativeKey},
            mouse::MouseButtonInput,
            ButtonState,
        },
        window::{CursorMoved, WindowEvent},
    };

    let (mut app, stage, _) = seedling();
    app.add_message::<WindowEvent>()
        .insert_resource(stage)
        .insert_resource(Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(1), ..default() })
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(Update, sample);

    let w = app.world_mut();
    let center = Vec2::new(640., 360.);
    let away = center + Vec2::X * 400.;
    let mut win = Window { focused: true, resolution: (1280, 720).into(), ..default() };
    win.set_cursor_position(Some(away));
    let window = w.spawn((win, PrimaryWindow)).id();
    let camera = Camera {
        computed: ComputedCameraValues {
            target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1280, 720), scale_factor: 1. }),
            clip_from_view: PerspectiveProjection::default().get_clip_from_view(),
            ..default()
        },
        ..default()
    };
    let low = low_ray(0.);
    let pose = GlobalTransform::from(Transform::from_translation(low.origin).looking_to(*low.direction, Vec3::Y));
    let ray = camera.viewport_to_world(&pose, center).unwrap();
    let soil = ray.get_point(-ray.origin.y / ray.direction.y);
    assert!(soil.xz().length() > ROOT_REACH);
    w.spawn((Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit }, camera, pose));

    // First tap is plain, then Shift goes down. On the next tap Shift is
    // already down and released afterwards. Both end with the cursor away.
    for shifted in [false, true] {
        let w = app.world_mut();
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.clear();
        mouse.press(MouseButton::Left);
        mouse.release(MouseButton::Left);
        for state in [ButtonState::Pressed, ButtonState::Released] {
            w.write_message(WindowEvent::MouseButtonInput(MouseButtonInput {
                button: MouseButton::Left,
                state,
                window,
            }));
        }
        let key_code = KeyCode::ShiftRight;
        let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
        let state = if shifted {
            keys.release(key_code);
            ButtonState::Released
        } else {
            keys.press(key_code);
            ButtonState::Pressed
        };
        w.write_message(WindowEvent::KeyboardInput(KeyboardInput {
            key_code,
            logical_key: Key::Unidentified(NativeKey::Unidentified),
            state,
            text: None,
            repeat: false,
            window,
        }));
        w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position: away, delta: Some(away - center) }));
        app.update();
        let stage = app.world().resource::<Stage>();
        if shifted {
            assert!(stage.stem.is_none(), "an uproot must not reuse the previous shoot");
        } else {
            let tray = app.world().resource::<Tray>();
            assert_eq!(stage.stem_hit(tray, ray, Some(soil), true, false), Some((Vec3::ZERO, 0, 7)));
        }
    }
}

#[test]
fn a_thin_stalk_can_be_targeted_from_every_side_even_on_the_axis() {
    let (mut app, stage, shoot) = seedling();
    let w = app.world_mut();
    assert!(w.get::<bevy::picking::mesh_picking::ray_cast::RayCastBackfaces>(shoot).is_some());
    for i in 0..16 {
        let yaw = Quat::from_rotation_y(i as f32 * std::f32::consts::TAU / 16.);
        for x in [-0.01, 0., 0.01] {
            let r = low_ray(x);
            let ray = Ray3d::new(yaw * r.origin, yaw * r.direction);
            let hit = front(w, &stage, ray).expect("click on the displayed stem");
            assert_eq!(hit.id, 7);
            assert!(hit.depth < ray.origin.distance(Vec3::Y * 0.5));
        }
    }
}

#[test]
fn only_the_front_wood_can_tend_and_empty_space_between_limbs_is_soil() {
    let (mut app, mut stage, shoot) = seedling();
    let w = app.world_mut();
    w.despawn(shoot);
    let root = stage.roots[&7].0;
    let shape = w.resource_mut::<Assets<Mesh>>().add(Cuboid::new(0.28, 2., 0.28));
    let post = |at| {
        (
            Mesh3d(shape.clone()),
            GlobalTransform::from_translation(at),
            Aabb::from_min_max(Vec3::new(-1., -1., -1.), Vec3::new(1., 1., 1.)),
            ViewVisibility::default(),
            InheritedVisibility::VISIBLE,
        )
    };
    let ray = low_ray(0.);
    w.spawn((post(Vec3::Y), GltfMeshName("Wood_Oak_L0".into()), ChildOf(root)));
    assert_eq!(front(w, &stage, ray).unwrap().id, 7);
    assert!(front(w, &stage, low_ray(0.45)).is_none());
    Arc::make_mut(stage.village.as_mut().unwrap()).growth.clear();
    assert!(front(w, &stage, ray).is_none());
    assert_eq!(SystemState::<Stems>::new(w).get_mut(w).unwrap().front(&stage, ray, Some(7)).unwrap().id, 7);
    Arc::make_mut(stage.village.as_mut().unwrap()).growth.insert(7, 0.45);
    let blocker = w.spawn((post(Vec3::new(0., 1., 1.)), PortraitObstacle)).id();
    assert!(front(w, &stage, ray).is_none());
    w.entity_mut(blocker).remove::<PortraitObstacle>().insert(GltfMeshName("Wood_Birch_L0".into()));
    assert!(front(w, &stage, ray).is_none());
}

#[test]
fn a_queued_stem_press_cannot_plant_or_tend_a_replacement_after_restore() {
    let mut world = HeadlessWorld::new(26);
    world.enable_island_v2_for_new_game().unwrap();
    let before = world.village_snapshot();
    let site = (83..=110)
        .flat_map(|x| (189..=201).map(move |z| [x as f32 + 0.2, z as f32 + 0.3]))
        .find(|&center| {
            world
                .shape_island(Shape::Grow {
                    kind: "hearth_oak".into(),
                    center,
                    radius: 0.75,
                    density: 1.,
                    erase: false,
                })
                .is_ok()
        })
        .unwrap();
    let shown = world.village_snapshot();
    let id = shown.latest();
    let tree = &shown.pieces[&id];
    let base = Vec3::new(tree.x, 0., tree.z);
    let queued = || Tray {
        tool: Tool::Grow(1),
        down: true,
        tend_only: true,
        queued: Some((base, false)),
        root_hit: Some((base.xz(), shown.revision, Some(id))),
        ..default()
    };
    let mut tray = queued();
    assert!(tray.actions(&world).is_empty());
    assert_eq!(tray.growth, Some((base.xz().to_array(), tray.radius)));
    assert_eq!(tray.tending.as_ref().unwrap().root.as_ref().unwrap().id, id);
    tray.aim(&world, base + Vec3::X * 250., false, false);
    assert!(tray.growth.is_none() && tray.actions(&world).is_empty());
    tray.aim(&world, base, false, false);
    assert!(tray.growth.is_some() && tray.actions(&world).is_empty());
    world.restore_village(before).unwrap();
    for replacement in [false, true] {
        if replacement {
            world
                .shape_island(Shape::Grow {
                    kind: "silver_birch".into(),
                    center: site,
                    radius: 0.75,
                    density: 1.,
                    erase: false,
                })
                .unwrap();
        }
        let mut stale = queued();
        assert!(stale.actions(&world).is_empty());
        assert!(stale.growth.is_none() && stale.tending.is_none() && !stale.down);
    }
}
