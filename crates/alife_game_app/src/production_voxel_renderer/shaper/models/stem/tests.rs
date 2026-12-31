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

