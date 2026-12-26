use super::*;

fn app() -> App {
    let mut app = App::new();
    app.init_resource::<Tray>()
        .init_resource::<hearthling::ferracotta::kiln::Kiln>()
        .init_resource::<Time<Real>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()))
        .add_systems(Update, input);
    app.world_mut().spawn((Window { focused: true, resolution: (1280, 720).into(), ..default() }, PrimaryWindow));
    app
}

#[test]
fn keyboard_can_open_and_cancel_without_a_pointer_on_the_island() {
    let mut app = app();
    for (key, opened) in [(KeyCode::F9, true), (KeyCode::Escape, false)] {
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        app.update();
        assert_eq!(app.world().resource::<Tray>().active(), opened, "{key:?}");
        assert!(!app.world().resource::<ButtonInput<KeyCode>>().just_pressed(key));
    }
}

#[test]
fn worker_shortcuts_leave_shaper_rotate_resize_and_cancel_to_the_editor() {
    let mut app = app();
    app.init_resource::<menu::MenuState>()
        .init_resource::<status_hud::HudInput>()
        .add_message::<bevy::input::keyboard::KeyboardInput>()
        .insert_resource(care_dock::tests::ux())
        .insert_resource(ProductionGpuBrainTickScheduleResource::new(0));
    let w = app.world_mut();
    w.resource_mut::<Tray>().act(Action::Toggle);
    for key in [KeyCode::Escape, KeyCode::BracketRight, KeyCode::KeyR] {
        w.resource_mut::<ButtonInput<KeyCode>>().press(key);
        assert!(!try_hud_input_between_ticks(w), "HUD stole {key:?}");
        assert!(!camera_navigation_only_between_ticks(w) || !is_camera_only_key(w, key), "camera stole {key:?}");
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    }
}

fn release_at(x: f32, focused: bool) -> App {
    use bevy::camera::{CameraProjection, ComputedCameraValues, PerspectiveProjection, RenderTargetInfo};

    let mut app = app();
    let w = app.world_mut();
    let mut window = w.query::<&mut Window>().single_mut(w).unwrap();
    window.set_cursor_position(Some(Vec2::new(640., 360.)));
    window.focused = focused;
    let camera = Transform::from_xyz(x, 80., 195.).looking_at(Vec3::new(x, 0., 195.), Vec3::NEG_Z);
    w.spawn((
        Camera3d::default(),
        Camera {
            computed: ComputedCameraValues {
                target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1280, 720), scale_factor: 1. }),
                clip_from_view: PerspectiveProjection { fov: 0.7, aspect_ratio: 16. / 9., near: 0.1, ..default() }
                    .get_clip_from_view(),
                ..default()
            },
            ..default()
        },
        GlobalTransform::from(camera),
    ));
    let mut tray = w.resource_mut::<Tray>();
    tray.act(Action::Toggle);
    tray.act(Action::Tab(Tab::Paths));
    tray.down = true;
    tray.hold = 0.075;
    tray.last = Some(Vec3::new(86., 0., 195.));
    tray.stroke = true;
    let mut buttons = w.resource_mut::<ButtonInput<MouseButton>>();
    buttons.press(MouseButton::Left);
    buttons.clear_just_pressed(MouseButton::Left);
    buttons.release(MouseButton::Left);
    app.update();
    app
}

#[test]
fn quick_path_release_keeps_the_unsampled_segment_and_its_undo_group() {
    // The live worker still owns the world during this input frame.
    let app = release_at(92., true);
    let tray = app.world().resource::<Tray>();
    assert!(!tray.down);
    let (end, _) = tray.queued.expect("final brush point");
    assert!((end.x - 92.).abs() < 0.01);
    assert_eq!(tray.last.unwrap().x, 86.);
    assert!(tray.stroke);
}

#[test]
fn stationary_or_unfocused_release_does_not_paint_again() {
    for (x, focused) in [(86., true), (92., false)] {
        let app = release_at(x, focused);
        let tray = app.world().resource::<Tray>();
        assert!(!tray.down && tray.queued.is_none() && tray.pending.is_none());
    }
}
