use super::*;

mod orbit;
mod pause;
mod picking;

fn app() -> App {
    let mut app = App::new();
    setup_input(&mut app);
    app.add_systems(Update, input);
    app.world_mut().spawn((Window { focused: true, resolution: (1280, 720).into(), ..default() }, PrimaryWindow));
    app
}

fn setup_input(app: &mut App) {
    app.add_message::<bevy::window::WindowEvent>()
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 0.))
        .init_resource::<Tray>()
        .init_resource::<hearthling::ferracotta::kiln::Kiln>()
        .init_resource::<Time<Real>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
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
fn shaper_wheel_routes_compact_tiles_and_world_zoom_once() {
    use bevy::input::mouse::{
        MouseScrollUnit::{Line, Pixel},
        MouseWheel,
    };
    let mut app = app();
    app.add_message::<MouseWheel>()
        .insert_resource(bevy::ui::UiScale(2.))
        .add_systems(Update, camera_navigation::zoom_camera.after(input));
    let w = app.world_mut();
    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
    let camera = w
        .spawn((
            Projection::Orthographic(OrthographicProjection::default_3d()),
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric },
        ))
        .id();
    let zoom = |app: &App| match app.world().get::<Projection>(camera).unwrap() {
        Projection::Orthographic(p) => p.scale,
        _ => unreachable!(),
    };
    let at = |app: &App, action| {
        tray::layout(app.world().resource::<Tray>(), Vec2::new(640., 360.))
            .into_iter()
            .find(|tile| tile.action == Some(action))
            .unwrap()
            .rect
            .center()
            * 2.
    };
    let wheel = |app: &mut App, point, unit, y| {
        let w = app.world_mut();
        w.get_mut::<Window>(window).unwrap().set_cursor_position(Some(point));
        w.write_message(MouseWheel { window, unit, x: 0., y, phase: bevy::input::touch::TouchPhase::Moved });
    };

    // The worker can see a new cursor before the first Shaper hover update.
    assert!(camera_navigation_only_between_ticks(app.world_mut()));
    let shortcut = at(&app, Action::Toggle);
    wheel(&mut app, shortcut, Line, -1.);
    drive_camera_between_ticks(app.world_mut());
    assert_eq!(zoom(&app), 1.);
    app.update();
    assert_eq!(zoom(&app), 1.);
    {
        let mut t = app.world_mut().resource_mut::<Tray>();
        t.act(Action::Toggle);
        t.act(Action::Tool(Tool::Build(3)));
        t.picked = Some(42);
        t.yaw = 1.25;
    }
    let card = at(&app, Action::Tool(Tool::Build(0)));
    let arrow = at(&app, Action::Previous);
    let undo = at(&app, Action::Undo);
    let gutter = (undo + at(&app, Action::Redo)) * 0.5;
    for (point, unit, y, page) in [
        (card, Line, -1., 1),
        (card, Line, -1., 2),
        // Only Cairn occupies the middle. Keep the pointer over the empty
        // first column to scroll back without hunting for a card.
        (card, Line, 1., 1),
        (arrow, Line, 1., 0),
        (card, Pixel, -40., 0),
        (card, Pixel, -60., 1),
        (arrow, Pixel, -800., 1),
        (undo, Line, 1., 1),
    ] {
        wheel(&mut app, point, unit, y);
        app.update();
        let t = app.world().resource::<Tray>();
        assert_eq!((t.page, t.tool, t.picked, t.yaw), (page, Tool::Build(3), Some(42), 1.25));
        assert_eq!(zoom(&app), 1.);
    }
    let hud = app.world_mut().spawn(UiPointer::Hovered).id();
    wheel(&mut app, arrow, Line, 1.);
    app.update();
    assert_eq!(app.world().resource::<Tray>().page, 1);
    assert_eq!(zoom(&app), 1.);
    let _ = app.world_mut().despawn(hud);
    wheel(&mut app, gutter, Line, 1.);
    app.update();
    assert!(zoom(&app) < 1.);
    let before = zoom(&app);
    app.insert_resource(settings_runtime::GamepadWorldInput { zoom_delta: 1., ..default() });
    wheel(&mut app, undo, Line, -1.);
    app.update();
    assert!(zoom(&app) < before);
    app.world_mut().remove_resource::<settings_runtime::GamepadWorldInput>();
    let before = zoom(&app);

    // A queued dab still belongs to the worker even after crossing the tray.
    let queued = Some((Vec3::new(92., 0., 195.), true));
    {
        let mut t = app.world_mut().resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Sculpt));
        t.down = true;
        t.queued = queued;
    }
    let sculpt = at(&app, Action::Tool(Tool::Brush(Brush::Raise)));
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    wheel(&mut app, sculpt, Line, -1.);
    app.update();
    let t = app.world().resource::<Tray>();
    assert_eq!((t.page, t.queued), (0, queued));
    assert_eq!(zoom(&app), before);
}

#[test]
fn a_compact_picker_owns_the_shaper_corner_until_closed() {
    let mut app = app();
    app.init_resource::<care_dock::State>().insert_resource(bevy::ui::UiScale(2.));
    let w = app.world_mut();
    let size = Vec2::new(640., 360.);
    let toggle = tray::layout(w.resource::<Tray>(), size)[0].rect.center();
    w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(toggle * 2.));
    for picker in [Some(false), Some(true), None] {
        let w = app.world_mut();
        care_dock::tests::open_picker(w, picker);
        let tiles = tray::interactive_layout(w.resource::<Tray>(), size, w.get_resource());
        assert_eq!(tiles.is_empty(), picker.is_some());
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.reset_all();
        mouse.press(MouseButton::Left);
        app.update();
        let w = app.world();
        let tray = w.resource::<Tray>();
        assert_eq!(tray.captured(), picker.is_none());
        assert_eq!(tray.active(), picker.is_none());
        assert!(w.resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.is_none());
    }
}

#[test]
fn held_shaper_shortcut_explains_the_satchel_click_without_taking_it_or_retrying() {
    let mut scene = island_world();
    let (mut tray, _, _) = plant_clear(&mut scene, "hearth_oak");
    advance_grow(&mut tray, &mut scene, 1.6);
    let acorn = tray.landing().unwrap().id;
    scene.begin_player_hold(acorn).unwrap();
    scene.store_held_item(acorn).unwrap();
    scene.take_stored_item(acorn, None).unwrap();

    let mut app = app();
    app.init_resource::<god_hand::HandInteraction>().add_systems(Update, notice::fade.after(input));
    let w = app.world_mut();
    w.resource_mut::<god_hand::HandInteraction>().pin(scene.player_held_object().unwrap());
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F9);
    app.update();
    let w = app.world_mut();
    assert_eq!(w.query::<&Text>().single(w).unwrap().0, "Shaper needs a free hand. Click clear ground to set down.");
    assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(acorn));
    assert!(!w.resource::<Tray>().captured());

    // The Hand owns the next click even with F9 still down.
    w.resource_mut::<ButtonInput<KeyCode>>().clear();
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    let w = app.world_mut();
    assert!(!w.resource::<Tray>().captured());
    assert!(w.resource::<ButtonInput<MouseButton>>().just_pressed(MouseButton::Left));
    assert_eq!(scene.release_player_hold().unwrap(), Some(acorn));
    w.resource_mut::<god_hand::HandInteraction>().stored();
    w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
    app.update();
    let w = app.world_mut();
    assert!(!w.resource::<Tray>().captured());
    assert!(w.query::<&notice::Notice>().iter(w).next().is_none());
    let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
    keys.release(KeyCode::F9);
    keys.press(KeyCode::F9);
    app.update();
    assert!(app.world().resource::<Tray>().active());
}

#[test]
fn held_shaper_shortcut_respects_remaps_chords_and_save_errors_during_a_drag() {
    use crate::player_settings::{BindableKey, BindingSlotIndex::Primary, GameAction};
    let mut app = app();
    let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
    settings.draft.kbm.rebind_key(GameAction::ToggleShaper, Primary, BindableKey::KeyC);
    app.insert_resource(settings)
        .init_resource::<god_hand::HandInteraction>()
        .init_resource::<save_feedback::SaveFeedbackState>()
        .add_systems(Update, notice::fade.after(input));
    let id = WorldEntityId(7);
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = Some(id);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    let press = |app: &mut App, key, ctrl| {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.reset_all();
        if ctrl {
            keys.press(KeyCode::ControlLeft);
        }
        keys.press(key);
        app.update();
        let w = app.world_mut();
        assert!(!w.resource::<Tray>().captured());
        assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(id));
        assert!(w.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left));
        w.query::<&Text>().iter(w).next().map(|t| t.0.clone())
    };
    assert_eq!(press(&mut app, KeyCode::F9, false), None);
    assert_eq!(press(&mut app, KeyCode::KeyC, true), None);
    app.init_resource::<ProductionConversationLineageUiState>();
    app.world_mut().resource_mut::<ProductionConversationLineageUiState>().open_player_speech_input();
    assert_eq!(press(&mut app, KeyCode::KeyC, false), None);
    app.world_mut().remove_resource::<ProductionConversationLineageUiState>();
    let hint = press(&mut app, KeyCode::KeyC, false).unwrap();
    assert_eq!(hint, "Shaper needs a free hand. Release over clear ground to set down.");
    app.world_mut()
        .resource_mut::<save_feedback::SaveFeedbackState>()
        .mark_failed("Quit save failed", Some("disk full"));
    assert_eq!(press(&mut app, KeyCode::KeyC, false), None);
    assert_eq!(app.world().resource::<save_feedback::SaveFeedbackState>().kind, save_feedback::SaveBannerKind::Failed);
}

#[test]
fn shaper_follows_both_bound_keys_and_leaves_the_previous_key_for_care() {
    use crate::player_settings::{BindableKey, BindingSlotIndex::*, GameAction};
    let mut app = app();
    let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
    settings.draft.kbm.rebind_key(GameAction::ToggleShaper, Primary, BindableKey::KeyC);
    settings.draft.kbm.rebind_key(GameAction::ToggleShaper, Secondary, BindableKey::KeyG);
    assert_eq!(settings.draft.kbm.slot_for(GameAction::Pet).primary, Some(BindableKey::F9));
    app.insert_resource(settings);
    let mut press = |key, ctrl, open, consumed| {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.reset_all();
        if ctrl {
            keys.press(KeyCode::ControlLeft);
        }
        keys.press(key);
        app.update();
        let tray = app.world().resource::<Tray>();
        assert_eq!(tray.active(), open, "{key:?}");
        assert_eq!(tray.toggle_key, "C");
        assert_eq!(!app.world().resource::<ButtonInput<KeyCode>>().just_pressed(key), consumed);
        tray.grid
    };
    press(KeyCode::F9, false, false, false);
    press(KeyCode::KeyC, true, false, false);
    let grid = press(KeyCode::KeyG, false, true, true);
    assert_ne!(grid, press(KeyCode::KeyG, false, true, true), "grid works inside Shaper");
    press(KeyCode::KeyC, false, false, true);
    let w = app.world_mut();
    let settings = &mut w.resource_mut::<settings_runtime::PlayerSettingsState>().draft.kbm;
    settings.clear_key(GameAction::ToggleShaper, Primary);
    settings.clear_key(GameAction::ToggleShaper, Secondary);
    w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    app.update();
    assert_eq!(app.world().resource::<Tray>().toggle_key, "Unbound");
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

pub(in crate::production_voxel_renderer) fn path_app(x: f32, focused: bool) -> App {
    let mut app = app();
    setup_path(app.world_mut(), x, focused);
    app
}

fn setup_path(w: &mut World, x: f32, focused: bool) {
    use bevy::camera::{CameraProjection, ComputedCameraValues, PerspectiveProjection, RenderTargetInfo};

    let mut window = w.query::<&mut Window>().single_mut(w).unwrap();
    window.set_cursor_position(Some(Vec2::new(640., 360.)));
    window.focused = focused;
    let camera = Transform::from_xyz(x, 80., 195.).looking_at(Vec3::new(x, 0., 195.), Vec3::NEG_Z);
    w.spawn((
        Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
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
}

fn station_press_and_move() -> (App, Vec2) {
    use bevy::window::WindowEvent;
    let mut app = path_app(92., true);
    let w = app.world_mut();
    w.resource_mut::<Tray>().act(Action::Toggle);
    let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
    let start = win.cursor_position().unwrap();
    let end = start + Vec2::X * 260.;
    win.set_cursor_position(Some(end));
    w.insert_resource(Fvr03ProductionVoxelSelectionResource {
        hovered: Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(WorldEntityId(77)),
            chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
            tile: None,
        }),
        selected: None,
    });
    w.write_message(WindowEvent::MouseButtonInput(bevy::input::mouse::MouseButtonInput {
        button: MouseButton::Left,
        state: bevy::input::ButtonState::Pressed,
        window,
    }));
    w.write_message(WindowEvent::CursorMoved(bevy::window::CursorMoved {
        position: end,
        delta: Some(end - start),
        window,
    }));
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    (app, start)
}

#[test]
fn closed_shaper_queues_the_button_down_ray_even_with_stale_creature_hover() {
    let (mut app, _) = station_press_and_move();
    app.update();
    let ray = app.world().resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.unwrap();
    assert!(ray.direction.y < -0.9999, "station sampled the end of the drag: {ray:?}");
}

#[test]
fn press_leaving_a_hud_control_neither_picks_a_station_nor_starts_a_build() {
    use bevy::ui::{ComputedNode, UiGlobalTransform};

    for open in [false, true] {
        let (mut app, start) = station_press_and_move();
        let w = app.world_mut();
        if open {
            let mut tray = w.resource_mut::<Tray>();
            tray.act(Action::Toggle);
            tray.act(Action::Tab(Tab::Build));
        }
        // A pillarboxed view puts the HUD origin inside the window.
        let offset = UVec2::new(160, 0);
        w.query_filtered::<&mut Camera, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap().viewport =
            Some(bevy::camera::Viewport {
                physical_position: offset,
                physical_size: UVec2::new(960, 720),
                ..default()
            });
        w.spawn((
            UiPointer::None,
            ComputedNode { size: Vec2::splat(40.), ..default() },
            UiGlobalTransform::from_translation(start - offset.as_vec2()),
            InheritedVisibility::VISIBLE,
        ));
        app.update();
        let tray = app.world().resource::<Tray>();
        assert_eq!(tray.block, open, "closed Shaper must yield to the HUD");
        assert!(!tray.down && tray.queued.is_none() && tray.pointer.is_none());
        assert!(app.world().resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.is_none());
    }
}

#[test]
fn shaper_right_press_on_a_control_cannot_orbit_or_cancel_after_leaving_it() {
    use bevy::input::{mouse::MouseButtonInput, ButtonState};
    use bevy::ui::{CalculatedClip, ComputedNode, UiGlobalTransform};
    use bevy::window::{CursorMoved, WindowEvent};

    let edge = Vec2::new(640., 240.);
    let ground = edge + Vec2::X * 80.;
    for (start, visibility, clipped, hud) in [
        (edge, InheritedVisibility::VISIBLE, false, true),
        (edge, InheritedVisibility::VISIBLE, true, false),
        (edge, InheritedVisibility::HIDDEN, false, false),
        (ground, InheritedVisibility::VISIBLE, false, false),
    ] {
        for (distance, picked) in [(2., None), (2., Some(42)), (80., Some(42))] {
            let mut app = path_app(92., true);
            app.insert_resource(bevy::ui::UiScale(1.5));
            let w = app.world_mut();
            let mut t = w.resource_mut::<Tray>();
            t.act(Action::Tab(Tab::Build));
            t.picked = picked;
            let piece = Piece { kind: STRUCTURES[0].into(), x: 92., z: 195., yaw: 0., scale: 1., born: 0 };
            t.preview = Some((piece.clone(), true));

            // The last logical pixel of the button is inside a scaled, inset
            // viewport. Even the two-pixel tap ends outside the button.
            let offset = UVec2::new(320, 0);
            let mut camera = w.query_filtered::<&mut Camera, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap();
            camera.computed.target_info =
                Some(bevy::camera::RenderTargetInfo { physical_size: UVec2::new(2560, 1440), scale_factor: 2. });
            camera.viewport = Some(bevy::camera::Viewport {
                physical_position: offset,
                physical_size: UVec2::new(1920, 1440),
                ..default()
            });
            w.spawn((
                UiPointer::None,
                ComputedNode { size: Vec2::splat(80.), ..default() },
                UiGlobalTransform::from_translation(edge * 2. - offset.as_vec2() - Vec2::X * 38.),
                visibility,
                if clipped { CalculatedClip::FullyClipped } else { default() },
            ));
            let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
            let end = start + Vec2::X * distance;
            win.set_cursor_position(Some(end));
            let button =
                |state| WindowEvent::MouseButtonInput(MouseButtonInput { button: MouseButton::Right, state, window });
            w.write_message(button(ButtonState::Pressed));
            w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position: end, delta: Some(end - start) }));
            w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
            // Split the move-tool tap across updates. Batch the ordinary tap and drag.
            if distance < 4. && picked.is_some() {
                app.update();
                assert_eq!(app.world().resource::<Tray>().right.is_none(), hud);
            }
            let w = app.world_mut();
            w.write_message(button(ButtonState::Released));
            w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
            app.update();
            let mut t = app.world_mut().resource_mut::<Tray>();
            assert_eq!(t.turn_sample(Some(end)), (!hud && distance >= 4.).then_some((start, end)));
            assert!(t.right.is_none() && t.pending.is_none() && t.queued.is_none());
            if hud || distance >= 4. {
                assert!(t.open);
                assert_eq!((t.tool, t.picked), (Tool::Build(0), picked));
                assert_eq!(t.preview, Some((piece, true)));
            } else {
                assert_eq!(t.open, picked.is_some());
                assert!(t.picked.is_none());
                if picked.is_some() {
                    assert_eq!(t.tool, Tool::Move);
                }
                assert!(t.preview.is_none());
            }
        }
    }
}

fn aim_studio(w: &mut World, scene: &HeadlessWorld) -> Piece {
    let i = STRUCTURES.iter().position(|&k| k == "studio").unwrap();
    let p = (75..=105)
        .flat_map(|x| (182..=205).map(move |z| (x, z)))
        .map(|(x, z)| Piece { kind: STRUCTURES[i].into(), x: x as f32, z: z as f32, yaw: 0., scale: 1., born: 0 })
        .find(|p| scene.preview_piece(p, None).is_ok())
        .unwrap();
    let camera = Transform::from_xyz(p.x, 80., p.z).looking_at(Vec3::new(p.x, 0., p.z), Vec3::NEG_Z);
    *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
        GlobalTransform::from(camera);
    let mut tray = w.resource_mut::<Tray>();
    tray.act(Action::Tab(Tab::Build));
    tray.act(Action::Tool(Tool::Build(i)));
    tray.aim(scene, Vec3::new(p.x, 0., p.z), false, false);
    assert!(matches!(tray.preview, Some((_, true))));
    p
}

fn shaper_hud(control: status_hud::Control) -> (App, Entity, Vec2) {
    use bevy::{
        camera::{RenderTargetInfo, Viewport},
        input::{
            mouse::{mouse_button_input_system, MouseButtonInput},
            touch::TouchInput,
        },
        picking::{DefaultPickingPlugins, PickingSystems},
        ui::{picking_backend::UiPickingPlugin, UiGlobalTransform, UiScale, UiStack},
        window::WindowResolution,
    };

    let mut app = care_dock::tests::layout_app(Vec2::new(1280., 720.));
    setup_input(&mut app);
    app.init_resource::<UiStack>()
        .insert_resource(UiScale(1.25))
        .add_message::<TouchInput>()
        .add_message::<MouseButtonInput>()
        .add_plugins((DefaultPickingPlugins, UiPickingPlugin))
        .add_systems(PreUpdate, (mouse_button_input_system, ui_kit::update_pointer.after(PickingSystems::Last)))
        .init_resource::<menu::MenuState>()
        .add_systems(
            Update,
            (interrupt.run_if(not(menu::world_input_allowed)), input.run_if(menu::world_input_allowed))
                .before(status_hud::collect_input),
        )
        .add_systems(Update, status_hud::collect_input);
    let w = app.world_mut();
    let old = w.query_filtered::<Entity, With<Camera2d>>().single(w).unwrap();
    w.despawn(old);
    w.query::<&mut Window>().single_mut(w).unwrap().resolution =
        WindowResolution::new(2560, 1440).with_scale_factor_override(2.);
    setup_path(w, 92., true);
    let offset = UVec2::new(160, 0);
    let mut camera = w.query_filtered::<&mut Camera, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap();
    camera.computed.target_info = Some(RenderTargetInfo { physical_size: UVec2::new(2560, 1440), scale_factor: 2. });
    camera.viewport = Some(Viewport { physical_position: offset, physical_size: UVec2::new(2240, 1440), ..default() });
    status_hud::spawn(w);
    status_hud::sync(w);
    app.update();

    // Supply just the visible strip and button in paint order, as in the care notice fixture.
    let w = app.world_mut();
    let (button, _, pose, node) = w
        .query::<(Entity, &status_hud::Control, &UiGlobalTransform, &ComputedNode)>()
        .iter(w)
        .find(|(_, action, ..)| **action == control)
        .unwrap();
    assert!(!node.is_empty());
    let center = (pose.affine().transform_point2(Vec2::ZERO) + offset.as_vec2()) / 2.;
    let strip = w.get::<ChildOf>(button).unwrap().parent();
    for e in [strip, button] {
        w.entity_mut(e).insert(InheritedVisibility::VISIBLE);
    }
    w.insert_resource(UiStack { partition: std::iter::once(0..2).collect(), uinodes: vec![strip, button] });
    (app, button, center)
}

fn hud_drag(app: &mut App, start: Vec2, end: Vec2, release: bool) {
    use bevy::{
        input::{mouse::MouseButtonInput, ButtonState},
        window::{CursorMoved, WindowEvent},
    };
    let w = app.world_mut();
    let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
    win.set_cursor_position(Some(end));
    let edge = |w: &mut World, state| {
        let button = MouseButtonInput { window, button: MouseButton::Left, state };
        w.write_message(WindowEvent::MouseButtonInput(button));
        w.write_message(button);
    };
    w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position: start, delta: None }));
    edge(w, ButtonState::Pressed);
    w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position: end, delta: Some(end - start) }));
    if release {
        edge(w, ButtonState::Released);
    }
    app.update();
}

#[test]
fn single_build_returns_control_without_replaying_the_placement_click() {
    let mut tray = Tray { open: true, return_to_hand: true, down: true, firing: Some(6), ..default() };
    tray.finish_placement();
    assert!(!tray.active() && tray.block && !tray.down && tray.firing.is_none());
    tray.block = false;
    assert!(!tray.captured());
    tray.act(Action::Toggle);
    tray.finish_placement();
    assert!(tray.active(), "the next build must start with a clean gesture");
}

#[test]
fn shaper_hud_fast_build_tap_places_once_without_clicking_pause() {
    let mut scene = island_world();
    let (mut app, button, pause) = shaper_hud(status_hud::Control::Pause);
    let p = aim_studio(app.world_mut(), &scene);
    hud_drag(&mut app, Vec2::new(640., 360.), pause, true);
    let w = app.world_mut();
    assert_eq!(w.get::<UiPointer>(button), Some(&UiPointer::Pressed), "Bevy picked the final hover");
    let mut tray = w.resource_mut::<Tray>();
    let (pos, _) = tray.queued.expect("grass press lost to HUD hover");
    assert!(pos.xz().distance(Vec2::new(p.x, p.z)) < 0.01);
    assert!(!tray.down);
    let actions = tray.actions(&scene);
    assert!(matches!(actions.as_slice(), [Shape::Place(_, None)]));
    tray.record(scene.shape_island(actions.into_iter().next().unwrap()).unwrap());
    assert!(tray.actions(&scene).is_empty());
    assert_eq!(tray.undo.len(), 1);
    assert_eq!(w.resource::<status_hud::HudInput>().action, None);
    assert!(w.resource::<ButtonInput<MouseButton>>().just_released(MouseButton::Left));
}

#[test]
fn shaper_hud_menu_press_never_builds_after_leaving_the_strip() {
    let (mut app, button, menu) = shaper_hud(status_hud::Control::Menu);
    aim_studio(app.world_mut(), &island_world());
    hud_drag(&mut app, menu, Vec2::new(640., 360.), true);
    let w = app.world();
    assert_eq!(w.get::<UiPointer>(button), Some(&UiPointer::None));
    let t = w.resource::<Tray>();
    assert!(t.block && !t.down && t.queued.is_none() && t.pending.is_none());
    assert!(w.resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.is_none());

    hud_drag(&mut app, menu, menu, true);
    let w = app.world();
    assert_eq!(w.resource::<status_hud::HudInput>().action, Some(status_hud::Control::Menu));
    assert!(w.resource::<Tray>().queued.is_none());

    app.world_mut().resource_mut::<menu::MenuState>().open_for_settings_test();
    hud_drag(&mut app, Vec2::new(640., 360.), menu, true);
    let w = app.world();
    assert!(w.resource::<Tray>().queued.is_none());
    assert!(w.resource::<ButtonInput<MouseButton>>().just_pressed(MouseButton::Left));
    assert_eq!(w.resource::<status_hud::HudInput>().action, None);
}

#[test]
fn shaper_hud_held_path_stops_at_the_strip_without_opening_menu() {
    let (mut app, _, menu) = shaper_hud(status_hud::Control::Menu);
    let start = Vec2::new(640., 360.);
    hud_drag(&mut app, start, menu, false);
    let w = app.world_mut();
    let mut tray = w.resource_mut::<Tray>();
    let scene = island_world();
    assert!(matches!(tray.actions(&scene).as_slice(), [Shape::Path { start, end, .. }] if start == end));
    assert!(!tray.down);
    let hud = w.resource::<status_hud::HudInput>();
    assert!(!hud.held && hud.action.is_none());
    assert!(w.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left));
    let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
    let position = start + Vec2::X * 150.;
    win.set_cursor_position(Some(position));
    w.write_message(bevy::window::WindowEvent::CursorMoved(bevy::window::CursorMoved {
        window,
        position,
        delta: Some(position - menu),
    }));
    app.update();
    let mut t = app.world_mut().resource_mut::<Tray>();
    assert!(!t.down && t.release.is_none() && t.actions(&scene).is_empty());
}

#[test]
fn shaper_hud_two_quick_strip_clicks_leave_the_worker_shortcut_available() {
    let (mut app, _, menu) = shaper_hud(status_hud::Control::Menu);
    app.world_mut().resource_mut::<Tray>().open = false;
    for _ in 0..2 {
        hud_drag(&mut app, menu, menu, true);
        let w = app.world_mut();
        assert!(w.resource::<ButtonInput<MouseButton>>().just_pressed(MouseButton::Left));
        assert!(!toggle_press_pending(w));
    }
}

#[test]
fn shaper_hud_toggle_owns_its_press_even_when_it_ends_on_menu() {
    let (mut app, _, menu) = shaper_hud(status_hud::Control::Menu);
    app.add_message::<bevy::input::keyboard::KeyboardInput>()
        .insert_resource(ProductionGpuBrainTickScheduleResource::new(0))
        .add_systems(
            PreUpdate,
            (|w: &mut World| {
                if w.resource::<ButtonInput<MouseButton>>().just_pressed(MouseButton::Left) {
                    assert!(!try_hud_input_between_ticks(w), "worker stole toggle");
                }
            })
            .after(ui_kit::update_pointer)
            .after(bevy::input::mouse::mouse_button_input_system),
        );
    for open in [true, false] {
        // Clear the preceding toggle's one-frame block before the next press.
        app.update();
        let t = app.world().resource::<Tray>();
        assert_eq!(t.open, open);
        assert!(!t.block);
        let toggle = tray::layout(t, Vec2::new(1280., 720.) / 1.25)
            .into_iter()
            .find(|tile| tile.action == Some(Action::Toggle))
            .unwrap()
            .rect
            .center()
            * 1.25;
        hud_drag(&mut app, toggle, menu, true);
        let w = app.world();
        assert_eq!(w.resource::<Tray>().open, !open);
        assert_eq!(w.resource::<status_hud::HudInput>().action, None);
    }
}

#[test]
fn fast_build_tap_uses_the_valid_preview_even_if_the_pointer_ends_over_undo() {
    use bevy::window::WindowEvent;
    let mut scene = island_world();
    let mut app = path_app(92., true);
    let w = app.world_mut();
    let p = aim_studio(w, &scene);
    let tray = w.resource::<Tray>();
    let end = tray::layout(tray, Vec2::new(1280., 720.))
        .into_iter()
        .find(|tile| tile.action == Some(Action::Undo))
        .unwrap()
        .rect
        .center();
    let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
    let start = win.cursor_position().unwrap();
    win.set_cursor_position(Some(end));
    let button = |state| {
        WindowEvent::MouseButtonInput(bevy::input::mouse::MouseButtonInput { button: MouseButton::Left, state, window })
    };
    w.write_message(button(bevy::input::ButtonState::Pressed));
    w.write_message(WindowEvent::CursorMoved(bevy::window::CursorMoved {
        window,
        position: end,
        delta: Some(end - start),
    }));
    w.write_message(button(bevy::input::ButtonState::Released));
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.press(MouseButton::Left);
    mouse.release(MouseButton::Left);
    app.update();
    let mut tray = app.world_mut().resource_mut::<Tray>();
    assert!(!tray.down && tray.history.is_empty());
    let (at, _) = tray.queued.expect("tap retained until the world returns");
    assert!(at.xz().distance(Vec2::new(p.x, p.z)) < 0.01);
    let actions = tray.actions(&scene);
    assert!(matches!(actions.as_slice(), [Shape::Place(_, None)]));
    tray.record(scene.shape_island(actions.into_iter().next().unwrap()).unwrap());
    assert!(tray.actions(&scene).is_empty());
    let village = scene.village_snapshot();
    let id = village.latest();
    assert_eq!(village.pieces[&id].kind, p.kind);
    assert!(village.forming.contains_key(&id));
    assert_eq!(tray.undo.len(), 1);
}

#[test]
fn shaper_resize_and_dpi_never_turn_a_page_press_into_a_build() {
    use bevy::{
        camera::RenderTargetInfo,
        window::{CursorMoved, WindowEvent, WindowResolution},
    };

    let next = |t: &Tray, size| {
        tray::layout(t, size).into_iter().find(|b| b.action == Some(Action::Page)).unwrap().rect.center()
    };
    let tap = |w: &mut World, at| {
        let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
        win.set_cursor_position(Some(at));
        w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position: at, delta: None }));
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        left_edge(w, true);
        left_edge(w, false);
    };
    for scale in [1.0_f32, 2.] {
        let mut scene = island_world();
        let mut app = path_app(92., true);
        let w = app.world_mut();
        let p = aim_studio(w, &scene);
        let tool = w.resource::<Tray>().tool;
        // Same compact tray, either enlarge the window or go from 200% to
        // 100% on the same physical target. The aspect ratio stays 16:9.
        let small = Vec2::new(640., 360.);
        let large = Vec2::new(1280., 720.);
        let physical_size = (small * scale).as_uvec2();
        let camera = w.query_filtered::<Entity, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
        w.get_mut::<Camera>(camera).unwrap().computed.target_info =
            Some(RenderTargetInfo { physical_size, scale_factor: scale });
        let mut win = w.query::<&mut Window>().single_mut(w).unwrap();
        win.resolution = WindowResolution::new(physical_size.x, physical_size.y).with_scale_factor_override(scale);
        assert_eq!(win.size(), small);
        let arrow = next(w.resource::<Tray>(), small);
        assert!(!tray::layout(w.resource::<Tray>(), large).iter().any(|b| b.rect.contains(arrow)));
        tap(w, arrow);
        // A new client size is visible to Update before the camera refresh.
        w.query::<&mut Window>().single_mut(w).unwrap().resolution = (1280, 720).into();
        app.update();
        let t = app.world().resource::<Tray>();
        assert!(t.queued.is_none() && t.pending.is_none(), "page press reached the world at {scale}x");
        assert!(t.block && t.preview.is_none() && t.pointer.is_none());
        assert_eq!((t.page, t.tool), (0, tool));

        let w = app.world_mut();
        assert_eq!(w.query::<&Text>().single(w).unwrap().0, "View changed. Click again.");
        w.get_mut::<Camera>(camera).unwrap().computed.target_info =
            Some(RenderTargetInfo { physical_size: large.as_uvec2(), scale_factor: 1. });
        let arrow = next(w.resource::<Tray>(), large);
        tap(w, arrow);
        app.update();
        let t = app.world().resource::<Tray>();
        assert_eq!((t.page, t.tool), (1, tool));
        assert!(t.block && t.queued.is_none());

        let w = app.world_mut();
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(large * 0.5));
        app.update();
        let mut t = app.world_mut().resource_mut::<Tray>();
        let at = t.pointer.expect("ground after resize");
        assert!(at.xz().distance(Vec2::new(p.x, p.z)) < 0.01);
        t.aim(&scene, at, false, false);
        let (preview, true) = t.preview.clone().unwrap() else { panic!("expected a legal Studio") };
        assert_eq!(preview.kind, p.kind);

        tap(app.world_mut(), large * 0.5);
        app.update();
        let mut t = app.world_mut().resource_mut::<Tray>();
        let actions = t.actions(&scene);
        assert!(matches!(actions.as_slice(), [Shape::Place(piece, None)] if piece == &preview));
        t.record(scene.shape_island(actions.into_iter().next().unwrap()).unwrap());
        assert!(t.actions(&scene).is_empty());
        assert_eq!(t.undo.len(), 1);
    }
}

#[test]
fn resized_shaper_never_applies_a_stale_erase_or_stroke_press() {
    for remove in [false, true] {
        let mut app = path_app(92., true);
        let w = app.world_mut();
        if remove {
            w.resource_mut::<Tray>().act(Action::Tool(Tool::Remove));
        }
        // The camera still describes the old 1280x720 view. This point is
        // valid ground in either window but the two rays differ.
        w.query::<&mut Window>().single_mut(w).unwrap().resolution = (1600, 900).into();
        w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(Vec2::new(640., 360.)));
        left_edge(w, true);
        app.update();
        let t = app.world().resource::<Tray>();
        assert!(t.block && !t.down && t.pointer.is_none());
        assert!(t.queued.is_none() && t.pending.is_none() && !t.stroke);
        let w = app.world_mut();
        assert_eq!(w.query::<&Text>().single(w).unwrap().0, "View changed. Click again.");
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        left_edge(w, false);
        app.update();
        let t = app.world().resource::<Tray>();
        assert!(t.queued.is_none() && t.pending.is_none() && t.release.is_none());
    }
}

#[test]
fn an_offscreen_camera_alone_cannot_place_an_edit() {
    let mut app = path_app(92., true);
    let w = app.world_mut();
    let camera = w.query_filtered::<Entity, With<Camera3d>>().single(w).unwrap();
    w.entity_mut(camera).remove::<Fvr03ProductionVoxelCamera>();
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    let tray = app.world().resource::<Tray>();
    assert!(tray.pointer.is_none() && tray.queued.is_none());
}

#[test]
fn station_pick_yields_to_planting_and_leading() {
    for gardening in [false, true] {
        let mut app = path_app(92., true);
        let w = app.world_mut();
        w.resource_mut::<Tray>().act(Action::Toggle);
        if gardening {
            w.init_resource::<care_dock::State>();
            w.resource_mut::<care_dock::State>().garden_armed = true;
        } else {
            w.init_resource::<god_hand::HandInteraction>();
            w.resource_mut::<god_hand::HandInteraction>().leading = Some(WorldEntityId(6));
        }
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        app.update();
        assert!(app.world().resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.is_none());
        assert!(!app.world().resource::<Tray>().captured());
    }
}

fn release_at(x: f32, focused: bool) -> App {
    let mut app = path_app(x, focused);
    let w = app.world_mut();
    let mut tray = w.resource_mut::<Tray>();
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
    let end = tray.release.expect("final brush point");
    assert!((end.x - 92.).abs() < 0.01);
    assert_eq!(tray.last.unwrap().x, 86.);
    assert!(tray.stroke);
}

#[test]
fn stationary_or_unfocused_release_does_not_paint_again() {
    for (x, focused) in [(86., true), (92., false)] {
        let app = release_at(x, focused);
        let tray = app.world().resource::<Tray>();
        assert!(!tray.down && tray.queued.is_none() && tray.release.is_none() && tray.pending.is_none());
    }
}

pub(super) fn island_world() -> alife_world::HeadlessWorld {
    let mut world = alife_world::HeadlessScenarioBuilder::new(1797992995685)
        .agent("walker", alife_core::OrganismId(1), Vec3f::ZERO)
        .build()
        .unwrap();
    world.enable_island_v2_for_new_game().unwrap();
    world
}

#[test]
fn moving_a_kiln_names_only_the_visible_unchanged_studio_and_keeps_the_move_armed() {
    let world = island_world();
    let village = world.village_snapshot();
    let (&studio_id, studio) = village.pieces.iter().find(|(_, p)| p.kind == "studio").unwrap();
    let (&kiln_id, kiln) = village.pieces.iter().find(|(_, p)| p.kind == "egg_incubator_cradle").unwrap();
    // The moving piece itself and its permitted Pavilion host are never blockers.
    let (&pavilion_id, pavilion) = village.pieces.iter().find(|(_, p)| p.kind == "hearth_pavilion").unwrap();
    assert!(!world.placement_blocked_by(kiln, Some(kiln_id), kiln_id));
    let nested = Piece { x: pavilion.x, z: pavilion.z, ..kiln.clone() };
    assert!(!world.placement_blocked_by(&nested, Some(kiln_id), pavilion_id));
    let y = world.terrain().unwrap().surface().height(studio.x, studio.z).unwrap();
    let at = Vec3::new(studio.x, y, studio.z);
    let camera = Transform::from_translation(at + Vec3::Y * 15.).looking_at(at, Vec3::NEG_Z);
    for (obscured, stale, expected) in [
        (false, false, "Overlaps Studio"),
        (true, false, "Overlaps another structure"),
        (false, true, "Overlaps another structure"),
    ] {
        let mut app = path_app(studio.x, true);
        let w = app.world_mut();
        *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
            GlobalTransform::from(camera);
        let mut displayed = village.clone();
        if stale {
            Arc::make_mut(&mut displayed).pieces.get_mut(&studio_id).unwrap().x += 0.25;
        }
        models::publish(w, Some(displayed));
        let mut bodies = vec![];
        if obscured {
            let mut walker = world.entity(world.entity_id("walker").unwrap()).unwrap().clone();
            walker.position = Vec3f::new(at.x, at.y + 4., at.z);
            bodies.push(walker);
        }
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
            LiveBrainPresentationFrame::try_new(vec![], world.tick(), bodies).unwrap(),
        ));
        let mut t = w.resource_mut::<Tray>();
        t.act(Action::Tool(Tool::Move));
        t.aim(&world, Vec3::new(kiln.x, 0., kiln.z), true, false);
        assert_eq!(t.picked, Some(kiln_id));
        left_edge(w, true);
        left_edge(w, false);
        app.update();
        let w = app.world_mut();
        let mut t = w.resource_mut::<Tray>();
        assert!(t.queued.is_some());
        assert!(t.actions(&world).is_empty());
        let (p, valid) = t.preview.as_ref().unwrap();
        assert!(!*valid && p.kind == kiln.kind);
        assert_eq!(world.preview_piece(p, t.picked), Err("Overlaps another structure"));
        assert_eq!(t.picked, Some(kiln_id));
        assert_eq!(t.status, expected);
        assert_eq!(tray::hint_at(&t, Vec2::new(640., 360.)), format!("Moving Kiln\n{expected}"));
        let rejection = t.blocked_placement.take().unwrap();
        let tool = t.tool;
        notice::blocked(&mut w.commands(), tool, rejection);
        w.flush();
        assert_eq!(w.query::<&Text>().single(w).unwrap().0, format!("Can't place here. {expected}."));
        assert_eq!(world.village_snapshot(), village);
    }
}

#[test]
fn bridge_can_span_the_river_but_cannot_land_an_end_in_it() {
    let world = island_world();
    let village = world.village_snapshot();
    let (&id, bridge) = village.pieces.iter().find(|(_, p)| p.kind == "wooden_bridge").unwrap();
    let i = STRUCTURES.iter().position(|&k| k == bridge.kind).unwrap();
    let mut t = Tray { open: true, tool: Tool::Build(i), picked: Some(id), yaw: bridge.yaw, ..default() };
    let center = Vec3::new(bridge.x, 0., bridge.z);
    assert!(world.island_water_at(center.x, center.z).is_some());
    t.aim(&world, center, false, false);
    assert!(matches!(t.preview, Some((_, true))));
    let shifted = center + Vec3::X * bridge.extent()[0];
    t.aim(&world, shifted, false, false);
    assert_eq!(world.preview_piece(&t.preview.as_ref().unwrap().0, Some(id)), Err("Needs dry footing"));
    assert_eq!(t.status, "Set both ends on dry land");
    t.aim(&world, shifted, true, false);
    assert_eq!(t.blocked_placement.as_ref().map(|b| b.reason.as_str()), Some(t.status.as_str()));
    assert!(t.actions(&world).is_empty());
}

#[test]
fn a_small_pool_inside_an_otherwise_clear_footprint_identifies_water_at_the_center() {
    let mut world = island_world();
    let i = STRUCTURES.iter().position(|&k| k == "studio").unwrap();
    let mut t = Tray { open: true, tool: Tool::Build(i), ..default() };
    let at = (75..=105)
        .flat_map(|x| (182..=205).map(move |z| Vec3::new(x as f32, 0., z as f32)))
        .find(|&pos| {
            t.aim(&world, pos, false, false);
            matches!(t.preview, Some((_, true)))
        })
        .unwrap();
    world
        .shape_island(Shape::Paint {
            tool: Brush::Water,
            center: [at.x, at.z],
            radius: 1.25,
            strength: 1.5,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
    assert!(world.island_water_at(at.x, at.z).is_some());
    t.aim(&world, at, true, false);
    assert_eq!(world.preview_piece(&t.preview.as_ref().unwrap().0, None), Err("Under water"));
    assert_eq!(t.status, "Water at the center");
    assert_eq!(t.blocked_placement.as_ref().map(|b| b.reason.as_str()), Some(t.status.as_str()));
    assert!(t.actions(&world).is_empty());
}

#[test]
fn a_dry_terrain_obstacle_is_not_water_at_the_center_or_corner() {
    use alife_world::{TerrainData, WorldTerrain};
    // The Island v2 bake has no obstacle boxes. Exercise the shared terrain
    // validator with a dry solid narrower than the Studio's footprint.
    let mut world = HeadlessWorld::new(42);
    let data = TerrainData {
        width: 2,
        depth: 2,
        origin_x: -10.,
        origin_z: -10.,
        spacing: 20.,
        heights: vec![2.; 4],
        obstacles: vec![[-0.1, -0.1, 0.1, 0.1, 2., 4.]],
        water_level: None,
    };
    world.enable_terrain_for_new_game(WorldTerrain::new(data, default()).unwrap(), Vec3f::ZERO).unwrap();
    let i = STRUCTURES.iter().position(|&k| k == "studio").unwrap();
    for (at, raw, expected) in [
        (Vec3::ZERO, "Under water", "Obstacle at the center"),
        (Vec3::new(2.15, 0., 1.7), "Needs dry footing", "Corners need clear, dry land"),
    ] {
        let mut t = Tray { open: true, tool: Tool::Build(i), ..default() };
        t.aim(&world, at, false, false);
        let (piece, valid) = t.preview.as_ref().unwrap();
        assert!(!*valid && world.island_water_at(piece.x, piece.z).is_none());
        assert_eq!(world.preview_piece(piece, None), Err(raw));
        assert_eq!(t.status, expected);
        t.aim(&world, at, true, false);
        assert_eq!(t.blocked_placement.as_ref().map(|b| b.reason.as_str()), Some(expected));
        assert!(t.actions(&world).is_empty());
    }
}

#[test]
fn history_feedback_ends_with_the_next_stroke_or_exit_but_a_workshop_message_survives() {
    use bevy::ecs::system::RunSystemOnce;
    let mut app = app();
    let w = app.world_mut();
    let shown = |w: &mut World| {
        w.flush();
        w.run_system_once(notice::fade).unwrap();
        w.query_filtered::<Entity, With<notice::Notice>>().iter(w).next().is_some()
    };
    w.resource_mut::<Tray>().act(Action::Toggle);
    notice::history(&mut w.commands(), "Edit restored.");
    assert!(shown(w));
    w.resource_mut::<Tray>().down = true;
    assert!(!shown(w));
    w.resource_mut::<Tray>().reset();
    notice::history(&mut w.commands(), "Last edit undone.");
    assert!(shown(w));
    w.resource_mut::<Tray>().act(Action::Cancel);
    assert!(!shown(w));
    notice::show(&mut w.commands(), "Clay ball created.");
    assert!(shown(w));
}

#[test]
fn a_building_keeps_showing_real_progress_after_the_hand_lets_go() {
    let mut world = island_world();
    let p = (83..=94)
        .flat_map(|x| (189..=192).map(move |z| (x, z)))
        .map(|(x, z)| Piece {
            kind: "wind_chime_arch".into(),
            x: x as f32,
            z: z as f32,
            yaw: std::f32::consts::PI / 12.,
            scale: 1.,
            born: 0,
        })
        .find(|p| world.preview_piece(p, None).is_ok())
        .unwrap();
    let duration = Village::duration(&p);
    let at = Vec3::new(p.x, 0., p.z);
    world.shape_island(Shape::Place(p, None)).unwrap();
    let id = world.village_snapshot().latest();
    let mut tray = Tray { open: true, tool: Tool::Move, ..default() };
    world.advance_shaping(0.6, Some(id), None).unwrap();
    tray.aim(&world, at, false, false);
    assert!(tray.status.contains("25% built"), "{}", tray.status);
    world.advance_shaping(duration * 0.25, None, None).unwrap();
    tray.aim(&world, at, false, false);
    assert!(tray.status.contains("50% built") && tray.status.contains("Click to move"));
    assert!(tray.status.contains("Shift + hold"));
    for held in [false, true] {
        tray.down = held;
        tray.queued = Some((at, true));
        assert!(tray.actions(&world).is_empty());
        assert_eq!(tray.firing, held.then_some(id));
        assert!(tray.picked.is_none() && tray.undo.is_empty());
        assert_eq!(tray.tool, Tool::Move);
    }
    world.advance_shaping(0.6, tray.firing, None).unwrap();
    assert_eq!(world.village_snapshot().progress(id), 0.75);
    tray.reset();
    assert!(tray.firing.is_none());
    // The building finishes while a Shift press is waiting for the world.
    tray.queued = Some((at, true));
    tray.down = true;
    world.advance_shaping(duration, None, None).unwrap();
    assert!(tray.actions(&world).is_empty());
    assert!(tray.picked.is_none() && tray.firing.is_none());
    tray.reset();
    tray.aim(&world, at, false, false);
    assert!(!tray.status.contains('%') && tray.status.contains("Click to move"));
    assert!(tray.pending.is_none() && tray.picked.is_none());
    tray.aim(&world, at, true, false);
    assert_eq!(tray.picked, Some(id));
}

fn advance_grow(tray: &mut Tray, world: &mut HeadlessWorld, seconds: f32) -> String {
    let step = tray.watch_growth(world);
    world.advance_shaping(seconds, None, tray.growth).unwrap();
    tray.finish_growth(&world.village_snapshot(), world, step);
    tray::hint(tray)
}

fn plant_clear(world: &mut HeadlessWorld, kind: &str) -> (Tray, u64, Vec3) {
    let index = FLORA.iter().position(|&k| k == kind).unwrap() + 1;
    let mut tray = Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(index), radius: 0.75, down: true, ..default() };
    let village = world.village_snapshot();
    for x in 83..=110 {
        for z in 189..=201 {
            let at = Vec3::new(x as f32, 0., z as f32);
            if village.pieces.values().any(|p| p.plant() && p.distance(at.x, at.z) < 5.)
                || world
                    .object_snapshot_map()
                    .values()
                    .any(|o| (o.position.x - at.x).hypot(o.position.z - at.z) <= o.radius + 1.5)
            {
                continue;
            }
            tray.last = None;
            tray.aim(world, at, true, false);
            let action = tray.actions(world).pop().unwrap();
            let Ok(old) = world.shape_island(action) else { continue };
            let v = world.village_snapshot();
            tray.planted(&v, &old, tray.growth.unwrap());
            tray.record(old);
            return (tray, v.latest(), at);
        }
    }
    panic!("no clear site for {kind}")
}

#[test]
fn grow_shows_the_witnessed_acorn_through_release_but_never_replays_it() {
    let mut world = island_world();
    let (mut tray, tree, at) = plant_clear(&mut world, "hearth_oak");
    assert_eq!(advance_grow(&mut tray, &mut world, 1.6), "Acorn dropped / Release");
    let label = format!("village-fruit-{tree}");
    let acorn = world.entity_id(&label).unwrap();
    assert_eq!(world.island_food(acorn).unwrap().variety, FoodVariety::HearthAcorn);
    assert_eq!(advance_grow(&mut tray, &mut world, 0.1), "Acorn dropped / Release");
    tray.reset();
    assert_eq!(tray::hint(&tray), "Acorn dropped / Esc then drag");
    tray.aim(&world, at + Vec3::X * 2., false, false);
    assert!(!advance_grow(&mut tray, &mut world, 0.1).contains("dropped"));
    tray.aim(&world, at, false, false);
    assert!(!advance_grow(&mut tray, &mut world, 0.1).contains("dropped"));
    for action in [Action::Undo, Action::Redo] {
        tray.act(action);
        let request = tray.history.pop_front().unwrap();
        tray.step_history(request, world.village_snapshot(), |v| world.restore_village(v));
        assert_eq!(world.entity_id(&label).is_some(), action == Action::Redo);
        assert!(!advance_grow(&mut tray, &mut world, 0.1).contains("dropped"));
    }
}

#[test]
fn grow_held_stem_keeps_only_its_own_acorn_across_maturity_and_release() {
    let mut initial = island_world();
    let (mut first, older, a) = plant_clear(&mut initial, "hearth_oak");
    for _ in 0..2 {
        advance_grow(&mut first, &mut initial, 0.2);
    }
    let (_, younger, b) = plant_clear(&mut initial, "hearth_oak");
    let shown = initial.village_snapshot();
    for (tree, base, mature) in [(older, a, 6), (younger, b, 8)] {
        let mut world = initial.clone();
        // Stem press, then a stationary ray onto soil near the root as
        // the camera pulls back. No fresh mesh hit to replace the cache.
        let mut tray = Tray {
            open: true,
            tab: Tab::Grow,
            tool: Tool::Grow(0),
            radius: a.distance(b) + 0.5,
            down: true,
            tend_only: true,
            root_hit: Some((base.xz(), shown.revision, Some(tree))),
            ..default()
        };
        tray.aim(&world, base, true, false);
        let soil = base + Vec3::X * 0.03;
        let label = format!("village-fruit-{tree}");
        for frame in 1..=11 {
            if frame > 1 {
                tray.aim(&world, soil, false, false);
            }
            assert!(tray.actions(&world).is_empty());
            let hint = advance_grow(&mut tray, &mut world, 0.2);
            assert!(tray.down && tray.tend_only);
            if frame < mature {
                assert!(hint.contains("% grown\nKeep holding"), "{hint}");
                assert!(world.entity_id(&label).is_none() && tray.landing().is_none());
            } else {
                assert_eq!(hint, "Acorn dropped / Release");
                let tag = tray.tending.as_ref().unwrap().dropped.unwrap();
                assert_eq!((tag.plant, tag.id), (tree, world.entity_id(&label).unwrap()));
                assert_eq!(tag.at, world.entity(tag.id).unwrap().position);
            }
        }
        let tag = tray.landing().unwrap();
        tray.reset();
        tray.aim(&world, soil, false, false);
        assert_eq!(advance_grow(&mut tray, &mut world, 0.1), "Acorn dropped / Esc then drag");
        assert!(tray.landing() == Some(tag));
    }
}

#[test]
fn grow_release_and_each_close_leave_the_same_passive_tag_for_eight_real_seconds() {
    use std::time::Duration;
    for close in ["Esc", "F9", "Right", "X"] {
        let mut scene = island_world();
        let (mut tray, _, at) = plant_clear(&mut scene, "hearth_oak");
        assert_eq!(advance_grow(&mut tray, &mut scene, 1.6), "Acorn dropped / Release");
        let drop = tray.landing().unwrap();
        let mut app = path_app(at.x, true);
        let w = app.world_mut();
        *w.query_filtered::<&mut GlobalTransform, With<Camera3d>>().single_mut(w).unwrap() =
            GlobalTransform::from(Transform::from_translation(at + Vec3::Y * 80.).looking_at(at, Vec3::NEG_Z));
        w.insert_resource(tray);
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.press(MouseButton::Left);
        mouse.clear_just_pressed(MouseButton::Left);
        mouse.release(MouseButton::Left);
        app.update();
        let w = app.world_mut();
        assert_eq!(tray::hint(w.resource::<Tray>()), "Acorn dropped / Esc then drag");
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        match close {
            "Esc" => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape),
            "F9" => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F9),
            "Right" => {
                let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
                mouse.press(MouseButton::Right);
                mouse.release(MouseButton::Right);
            }
            _ => {
                // A world update on the way to the X already ended the plot receipt.
                let mut t = w.resource_mut::<Tray>();
                t.pointer = Some(at + Vec3::X * 3.);
                assert!(!advance_grow(&mut t, &mut scene, 0.1).contains("dropped"));
                let x = tray::layout(&t, Vec2::new(1280., 720.))
                    .into_iter()
                    .find(|b| b.action == Some(Action::Toggle))
                    .unwrap()
                    .rect
                    .center();
                w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(x));
                w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
            }
        }
        let frame =
            LiveBrainPresentationFrame::try_new(vec![], Tick::ZERO, vec![scene.entity(drop.id).unwrap().clone()])
                .unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
        w.init_resource::<Assets<Image>>();
        w.init_resource::<tray::Display>();
        w.resource_mut::<tray::Display>().portraits.insert("hearth_oak", default());
        app.add_systems(PostUpdate, tray::draw);
        app.update();
        let w = app.world_mut();
        assert!(!w.resource::<Tray>().active(), "{close}");
        assert!(w.query::<&Landing>().single(w).is_ok_and(|tag| *tag == drop));
        assert!(w.query::<&Text>().iter(w).any(|text| text.0 == "Hearth acorn"));
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.resource_mut::<Time<Real>>().advance_by(Duration::from_secs(7));
        app.update();
        let w = app.world_mut();
        assert!(!w.resource::<Tray>().captured());
        assert!(w.resource::<Tray>().landing() == Some(drop));
        w.resource_mut::<Time<Real>>().advance_by(Duration::from_secs(1));
        app.update();
        let w = app.world_mut();
        assert!(w.resource::<Tray>().landing().is_none());
        assert!(w.query::<&Landing>().iter(w).next().is_none());
    }
}

#[test]
fn grow_handoff_never_replays_after_pickup_move_replacement_or_interruption() {
    let mut scene = island_world();
    let (mut tray, _, _) = plant_clear(&mut scene, "hearth_oak");
    advance_grow(&mut tray, &mut scene, 1.6);
    let drop = tray.landing().unwrap();
    tray.act(Action::Cancel);
    let mut changed = scene.clone();
    changed.begin_player_hold(drop.id).unwrap();
    let mut moved = scene.clone();
    moved.editor_move_object(drop.id, Vec3f::new(drop.at.x + 0.25, drop.at.y, drop.at.z)).unwrap();
    let mut replaced = scene.clone();
    replaced.set_food_variety(drop.id, FoodVariety::Sunberry).unwrap();
    let mut removed = scene.clone();
    removed.editor_remove_object(drop.id).unwrap();
    for stale in [changed, moved, replaced, removed] {
        tray.remember_landing(drop);
        tray.watch_growth(&stale);
        tray.watch_growth(&scene);
        assert!(tray.landing().is_none());
    }
    for action in [Action::Toggle, Action::Tool(Tool::Grow(0)), Action::Undo] {
        tray.remember_landing(drop);
        tray.act(action);
        assert!(tray.landing().is_none());
    }
    tray.remember_landing(drop);
    tray.interrupt();
    assert!(tray.landing().is_none());
}

#[test]
fn grow_landing_is_the_new_food_and_cannot_follow_or_replay_a_moved_drop() {
    let mut world = island_world();
    let (mut tray, tree, point) = plant_clear(&mut world, "hearth_oak");
    advance_grow(&mut tray, &mut world, 1.6);
    let drop = tray.tending.as_ref().unwrap().dropped.unwrap();
    assert_eq!(drop.plant, tree);
    assert_eq!(world.entity_id(&format!("village-fruit-{tree}")), Some(drop.id));
    assert_eq!(drop.at, world.entity(drop.id).unwrap().position);
    assert!((drop.at.x - point.x).hypot(drop.at.z - point.z) > 0.5);

    let mut changed = world.clone();
    changed.set_food_variety(drop.id, FoodVariety::Sunberry).unwrap();
    assert!(!drop.present(&changed));
    changed.editor_remove_object(drop.id).unwrap();
    assert!(!drop.present(&changed));

    changed = world.clone();
    changed.begin_player_hold(drop.id).unwrap();
    assert!(!drop.present(&changed));

    let mut moved = drop.at;
    moved.x += 0.25;
    world.editor_move_object(drop.id, moved).unwrap();
    assert!(!advance_grow(&mut tray, &mut world, 0.1).contains("dropped"));
    world.editor_move_object(drop.id, drop.at).unwrap();
    assert!(!advance_grow(&mut tray, &mut world, 0.1).contains("dropped"));
    assert!(tray.tending.as_ref().unwrap().dropped.is_none());
}

#[test]
fn grow_marker_projects_the_live_root_and_passes_input_through_every_node() {
    use bevy::camera::{ComputedCameraValues, PerspectiveProjection, RenderTargetInfo, Viewport};
    use bevy::ecs::system::RunSystemOnce;
    use bevy::ui::{FocusPolicy, UiScale, Val2};
    use live_food_projection::LiveCareObject;

    let mut scene = island_world();
    let (mut tray, _, _) = plant_clear(&mut scene, "hearth_oak");
    advance_grow(&mut tray, &mut scene, 1.6);
    let drop = tray.tending.as_ref().unwrap().dropped.unwrap();
    let food = scene.entity(drop.id).unwrap();
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    let at = live_food_projection::care_object_center(food, true, &surface);
    let mut w = World::new();
    w.insert_resource(surface);
    w.insert_resource(UiScale(1.25));
    w.init_resource::<tray::Display>();
    let publish = |w: &mut World, o| {
        let frame = LiveBrainPresentationFrame::try_new(vec![], Tick::ZERO, vec![o]).unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
    };
    publish(&mut w, food.clone());
    assert!(landing::available(&w, drop));
    w.init_resource::<care_dock::State>();
    care_dock::tests::open_picker(&mut w, Some(true));
    assert!(!landing::available(&w, drop));
    care_dock::tests::open_picker(&mut w, None);
    w.init_resource::<god_hand::HandInteraction>();
    w.resource_mut::<god_hand::HandInteraction>().held = Some(drop.id);
    assert!(!landing::available(&w, drop));
    w.resource_mut::<god_hand::HandInteraction>().held = None;
    assert!(landing::available(&w, drop));
    let parent = w.spawn_empty().id();
    landing::spawn(&mut w, parent, drop);
    let marker = w.query_filtered::<Entity, With<Landing>>().single(&w).unwrap();
    assert_eq!(w.query::<&Text>().single(&w).unwrap().0, "Hearth acorn");
    let mut nodes = w.query::<(&Node, &Pickable, &FocusPolicy)>();
    assert_eq!(nodes.iter(&w).count(), 3);
    for (_, pick, focus) in nodes.iter(&w) {
        assert!(!pick.is_hoverable && !pick.should_block_lower && matches!(focus, FocusPolicy::Pass));
    }
    let mut lens = Projection::Perspective(PerspectiveProjection::default());
    lens.update(800., 600.);
    let camera = Camera {
        viewport: Some(Viewport {
            physical_position: UVec2::new(200, 100),
            physical_size: UVec2::new(800, 600),
            ..default()
        }),
        computed: ComputedCameraValues {
            target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1280, 720), scale_factor: 1. }),
            clip_from_view: lens.get_clip_from_view(),
            ..default()
        },
        ..default()
    };
    let view = |offset| GlobalTransform::from(Transform::from_translation(at + offset));
    let camera = w
        .spawn((camera, Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit }, view(Vec3::Z * 8.)))
        .id();
    let visible = |w: &mut World| {
        w.run_system_once(landing::sync).unwrap();
        *w.get::<Visibility>(marker).unwrap() != Visibility::Hidden
    };
    let root =
        w.spawn((LiveCareObject(WorldEntityId(drop.id.raw() + 1)), view(Vec3::ZERO), Visibility::Inherited)).id();
    assert!(!visible(&mut w));
    w.entity_mut(root).insert(LiveCareObject(drop.id));
    assert!(visible(&mut w));
    // Viewport center (600,400), divided by UI scale, less the tip offset.
    assert_eq!(w.get::<UiTransform>(marker).unwrap().translation, Val2::px(420., 290.));
    w.entity_mut(root).insert(Visibility::Hidden);
    assert!(!visible(&mut w));
    w.entity_mut(root).insert((Visibility::Inherited, view(Vec3::X)));
    assert!(!visible(&mut w));
    w.entity_mut(root).insert(view(Vec3::ZERO));
    // The tip can be inside the viewport but under the actual Grow tray.
    w.resource_mut::<tray::Display>().tiles = tray::layout(&tray, Vec2::new(960., 480.));
    assert!(!visible(&mut w));
    w.resource_mut::<tray::Display>().tiles.clear();
    w.resource_mut::<tray::Display>().dock_top = Some(319.);
    assert!(!visible(&mut w));
    w.resource_mut::<tray::Display>().dock_top = None;
    for offset in [Vec3::Z * 8. + Vec3::X * 30., Vec3::NEG_Z * 8.] {
        w.entity_mut(camera).insert(view(offset));
        assert!(!visible(&mut w));
    }
    w.entity_mut(camera).insert(view(Vec3::Z * 8.));
    w.get_mut::<Camera>(camera).unwrap().is_active = false;
    assert!(!visible(&mut w));
    w.get_mut::<Camera>(camera).unwrap().is_active = true;
    assert!(visible(&mut w));
    w.init_resource::<menu::MenuState>();
    w.resource_mut::<menu::MenuState>().open_for_settings_test();
    assert!(!visible(&mut w));
    w.remove_resource::<menu::MenuState>();
    let mut picked = food.clone();
    picked.label = format!("village-picked-{}", drop.plant);
    publish(&mut w, picked);
    assert!(!landing::available(&w, drop));
    assert!(!visible(&mut w));
    let mut stale = food.clone();
    stale.carried_by = Some(OrganismId(1));
    publish(&mut w, stale.clone());
    assert!(!visible(&mut w));
    stale.carried_by = None;
    stale.consumed = true;
    publish(&mut w, stale);
    assert!(!visible(&mut w));
    w.despawn(parent);
    assert!(w.get::<Landing>(marker).is_none());
}

#[test]
fn grow_passive_drop_keeps_the_slowest_progress_and_ends_on_interruption() {
    let mut world = island_world();
    let (mut tray, _, at) = plant_clear(&mut world, "hearth_oak");
    advance_grow(&mut tray, &mut world, 0.8);
    let (_, _, other) = plant_clear(&mut world, "hearth_oak");
    tray.growth = Some(([at.x, at.z], at.distance(other) + 0.1));
    tray.follow_growth(&world.village_snapshot());
    tray.reset();
    assert_eq!(advance_grow(&mut tray, &mut world, 40.), "Acorn dropped / 50% / Hold to speed up");
    tray.interrupt();
    assert!(!advance_grow(&mut tray, &mut world, 40.).contains("dropped"));
}

#[test]
fn grow_ignores_a_blocked_or_preexisting_drop_even_when_another_oak_produces() {
    let mut initial = island_world();
    let (mut tray, tree, at) = plant_clear(&mut initial, "hearth_oak");
    let (_, other, _) = plant_clear(&mut initial, "hearth_oak");
    let label = format!("village-fruit-{tree}");
    for blocked in [true, false] {
        let mut world = initial.clone();
        let object = world
            .editor_spawn_object(alife_world::WorldEditorSpawnSpec {
                label: if blocked { "blocker".into() } else { label.clone() },
                kind: if blocked { alife_world::WorldObjectKind::Obstacle } else { alife_world::WorldObjectKind::Food },
                organism_id: None,
                position: Vec3f::new(at.x, world.terrain().unwrap().surface().height(at.x, at.z).unwrap(), at.z),
                // Cover both drop rings beyond even the largest planted oak.
                radius: if blocked { 5. } else { 0.2 },
                nutrition: if blocked { 0. } else { 0.5 },
                hazard_pain: 0.,
                token_id: None,
            })
            .unwrap();
        if !blocked {
            world.set_food_variety(object, FoodVariety::HearthAcorn).unwrap();
        }
        tray.tending = None;
        assert_eq!(advance_grow(&mut tray, &mut world, 80.), "Grown here / Release");
        assert!(tray.tending.as_ref().unwrap().dropped.is_none());
        assert_eq!(world.entity_id(&label), (!blocked).then_some(object));
        assert!(world.entity_id(&format!("village-fruit-{other}")).is_some());
    }
}

#[test]
fn tending_a_dry_lotus_explains_how_to_restart_growth() {
    let mut world = HeadlessWorld::new(26);
    world.enable_island_v2_for_new_game().unwrap();
    let at = Vec3::new(90., 0., 202.5);
    let center = [at.x, at.z];
    let paint = |tool| Shape::Paint { tool, center, radius: 2.8, strength: 0.15, softness: 0.65, target: 0. };
    world.shape_island(paint(Brush::Scoop)).unwrap();
    world.shape_island(paint(Brush::Spring)).unwrap();
    world
        .shape_island(Shape::Grow { kind: "lotus_pad_bloom".into(), center, radius: 1., density: 0.24, erase: false })
        .unwrap();
    let pad = world.village_snapshot().latest();
    world.advance_shaping(0.4, None, Some((center, 1.))).unwrap();
    let wet = world.shape_island(paint(Brush::Drain)).unwrap();
    let index = FLORA.iter().position(|&k| k == "lotus_pad_bloom").unwrap() + 1;
    let mut tray = Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(index), radius: 1., down: true, ..default() };
    tray.aim(&world, at, true, false);
    assert!(tray.pending.is_none() && tray.tend_only);
    let dry = advance_grow(&mut tray, &mut world, 2.);
    assert!(dry.contains("Lotus / Dry at 25%") && dry.contains("Sculpt / Water or Spring"), "{dry}");
    assert!(!dry.contains("holding"));
    assert_eq!(world.village_snapshot().progress(pad), 0.25);
    world.restore_village(wet).unwrap();
    let back = advance_grow(&mut tray, &mut world, 0.4);
    assert!(back.contains("50% grown") && !back.contains("Dry"), "{back}");
}

#[test]
fn grow_follows_real_progress_through_release_and_tending_an_occupied_spot() {
    let mut world = island_world();
    let (mut tray, _, at) = plant_clear(&mut world, "sunberry_bush");
    let held = advance_grow(&mut tray, &mut world, 0.4);
    assert!(held.contains("Planted 1") && held.contains("25%") && held.contains("Keep holding"), "{held}");
    tray.reset();
    let passive = advance_grow(&mut tray, &mut world, 8.);
    assert!(passive.contains("50%") && passive.contains("Hold to speed up"), "{passive}");

    // A direct hold tends the bush without even submitting a planting edit.
    tray.act(Action::Tool(Tool::Grow(0)));
    tray.down = true;
    tray.aim(&world, at, true, false);
    assert!(tray.actions(&world).is_empty());
    let tending = advance_grow(&mut tray, &mut world, 0.4);
    assert!(tending.contains("75%") && !tending.contains("Planted") && !tending.contains("ground"), "{tending}");
    let done = advance_grow(&mut tray, &mut world, 0.4);
    assert_eq!(done, "Fruit dropped / Release");
    assert_eq!(tray.undo.len(), 1);
    tray.reset();
    assert_eq!(tray::hint(&tray), "Fruit dropped / Esc then drag");
    tray.act(Action::Erase);
    assert!(tray::hint(&tray).contains("Uproot") && !tray::hint(&tray).contains("dropped"));
}

#[test]
fn grow_inspects_one_root_and_resumes_the_area_without_editing_history() {
    let mut world = island_world();
    let (mut tray, oak, at) = plant_clear(&mut world, "hearth_oak");
    advance_grow(&mut tray, &mut world, 0.4);
    let (_, other, near) = plant_clear(&mut world, "silver_birch");
    tray.interrupt();
    tray.act(Action::Tab(Tab::Grow));
    tray.radius = 24.;
    tray.power = 3.;
    let before = world.village_snapshot();
    tray.redo.push(before.clone());
    let base = at + Vec3::X * 0.3;
    assert!(near.distance(base) < tray.radius);
    tray.aim(&world, base, false, false);
    assert_eq!(tray::hint(&tray), "Hearth oak / 25% grown\nHold to tend");
    assert!(tray.growth.is_none() && tray.actions(&world).is_empty());
    assert_eq!(advance_grow(&mut tray, &mut world, 8.), "Hearth oak / 35% grown\nHold to tend");
    tray.aim(&world, near, false, false);
    assert_eq!(tray::hint(&tray), "Silver birch / 10% grown\nHold to tend");

    // Button-down arrived while the worker had the world. No extra planting
    // even when it returns, or when a held pointer jitters near the trunk.
    tray.interrupt();
    tray.queued = Some((base, false));
    tray.down = true;
    assert!(tray.actions(&world).is_empty());
    assert_eq!(tray.growth, Some(([base.x, base.z], tray.radius)));
    tray.aim(&world, at, false, false);
    assert!(tray.actions(&world).is_empty());
    assert_eq!(advance_grow(&mut tray, &mut world, 0.4), "Hearth oak / 60% grown\nKeep holding");
    let after = world.village_snapshot();
    assert_eq!(after.pieces, before.pieces);
    assert_eq!(after.revision, before.revision);
    assert!((after.progress(oak) - 0.6).abs() < 0.001 && (after.progress(other) - 0.35).abs() < 0.001);
    assert!(!tray.stroke && tray.undo.len() == 1 && tray.redo.len() == 1);
    tray.interrupt();
    assert!(tray.growth.is_none() && tray.tending.is_none() && !tray.down);
    tray.aim(&world, at, false, false);
    assert!(tray.growth.is_none() && tray::hint(&tray).contains("Hold to tend"));
}

#[test]
fn grow_worker_gap_and_lost_focus_cannot_continue_an_interrupted_hold() {
    let mut scene = island_world();
    let (mut tray, _, at) = plant_clear(&mut scene, "hearth_oak");
    tray.interrupt();
    tray.aim(&scene, at, false, false);
    let mut app = path_app(at.x, true);
    let w = app.world_mut();
    *w.query_filtered::<&mut GlobalTransform, With<Camera3d>>().single_mut(w).unwrap() =
        GlobalTransform::from(Transform::from_translation(at + Vec3::Y * 80.).looking_at(at, Vec3::NEG_Z));
    w.insert_resource(tray);
    w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(Vec2::new(720., 360.)));
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<Tray>().tending.is_none());
    w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(Vec2::new(640., 360.)));
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    let w = app.world_mut();
    let mut t = w.resource_mut::<Tray>();
    assert!(t.queued.is_some() && t.actions(&scene).is_empty());
    assert!(t.down && t.growth.is_some() && tray::hint(&t).contains("Keep holding"));
    w.resource_mut::<ButtonInput<MouseButton>>().clear_just_pressed(MouseButton::Left);
    for focused in [false, true] {
        let w = app.world_mut();
        w.query::<&mut Window>().single_mut(w).unwrap().focused = focused;
        app.update();
        let t = app.world().resource::<Tray>();
        assert!(!t.down && t.growth.is_none() && t.tending.is_none());
        assert!(t.queued.is_none() && t.pending.is_none() && t.release.is_none());
    }
}

#[test]
fn a_hold_begun_on_a_root_never_turns_into_a_paint_or_erase_stroke() {
    let mut world = island_world();
    let (mut tray, _, at) = plant_clear(&mut world, "hearth_oak");
    let away = at + Vec3::X * 3.;
    tray.interrupt();
    tray.down = true;
    tray.aim(&world, at, true, false);
    assert!(tray.growth.is_some());
    tray.aim(&world, away, false, false);
    assert_eq!(tray::hint(&tray), "Release to finish tending");
    assert!(tray.growth.is_none() && tray.actions(&world).is_empty());
    // Changing the modifier clears hover text in the input system. It
    // cannot turn a return to the same root into an uproot.
    tray.clear_status();
    tray.aim(&world, at, false, true);
    assert!(tray.growth.is_none() && tray.actions(&world).is_empty());
    tray.aim(&world, at, false, false);
    assert!(tray.growth.is_some() && tray.actions(&world).is_empty());

    // Both endpoints arrived while the worker was away. The release
    // on open soil still belongs to the original hold.
    tray.interrupt();
    tray.queued = Some((at, false));
    tray.release = Some(away);
    assert!(tray.actions(&world).is_empty());
    assert!(tray.growth.is_none() && !tray.down && !tray.stroke && tray.undo.len() == 1);
    tray.reset();
    tray.down = true;
    tray.aim(&world, away, true, false);
    assert!(matches!(tray.actions(&world).as_slice(), [Shape::Grow { erase: false, .. }]));
}

#[test]
fn grow_allows_planting_beside_a_root_dragging_across_it_and_uprooting() {
    let mut world = island_world();
    let (mut tray, _, at) = plant_clear(&mut world, "hearth_oak");
    tray.interrupt();
    tray.radius = 8.;
    tray.power = 3.;
    tray.down = true;
    let beside = at + Vec3::X * 1.5;
    tray.aim(&world, beside, true, false);
    assert!(matches!(tray.pending.take(), Some(Shape::Grow { erase: false, .. })));
    tray.aim(&world, at + Vec3::X * 6., false, false);
    assert!(tray.pending.take().is_some());
    tray.aim(&world, at, false, false);
    assert!(matches!(tray.pending.take(), Some(Shape::Grow { erase: false, .. })));

    for shift in [true, false] {
        tray.interrupt();
        tray.erase = !shift;
        tray.down = true;
        tray.aim(&world, at, true, shift);
        assert!(tray.tending.is_none() && tray.growth.is_none());
        assert!(matches!(tray.pending.take(), Some(Shape::Grow { kind, erase: true, .. }) if kind == "hearth_oak"));
    }
}

#[test]
fn grow_revisits_only_the_loose_fresh_acorn_without_replaying_the_drop() {
    let mut world = island_world();
    let (mut tray, tree, at) = plant_clear(&mut world, "hearth_oak");
    tray.interrupt();
    world.advance_shaping(80., None, None).unwrap();
    let id = world.entity_id(&format!("village-fruit-{tree}")).unwrap();
    let key = world.entity(id).unwrap().tracking_key;
    tray.aim(&world, at, false, false);
    let tag = tray.landing().unwrap();
    assert_eq!((tag.plant, tag.id), (tree, id));
    assert_eq!(tray::hint(&tray), "Hearth oak / Fully grown\nHearth acorn / Esc then drag");
    assert!(tray.actions(&world).is_empty() && world.player_held_object().is_none());
    assert_eq!(world.entity(id).unwrap().tracking_key, key);
    tray.act(Action::Cancel);
    assert!(tray.landing() == Some(tag));
    tray.act(Action::Toggle);
    assert!(tray.landing().is_none());
    tray.aim(&world, at, false, false);
    assert!(tray.landing() == Some(tag));
    let mut moved = tag.at;
    moved.x += 0.25;
    world.editor_move_object(id, moved).unwrap();
    tray.aim(&world, at, false, false);
    advance_grow(&mut tray, &mut world, 0.1);
    assert!(tray.landing().is_none());
    world.editor_move_object(id, tag.at).unwrap();
    tray.aim(&world, at, false, false);
    advance_grow(&mut tray, &mut world, 0.1);
    assert!(tray.landing().is_none());
    world.begin_player_hold(id).unwrap();
    tray.interrupt();
    tray.aim(&world, at, false, false);
    assert!(tray.landing().is_none() && !tray::hint(&tray).contains("drag"));
}

#[test]
fn grow_swipe_reports_the_slowest_plant_inside_the_current_brush() {
    let mut village = Village::default();
    for (id, x, kind, progress) in
        [(1, 0., "hearth_oak", 0.1), (2, 4., "sunberry_bush", 0.76), (3, 5., "silver_birch", 0.38)]
    {
        village.pieces.insert(id, Piece { kind: kind.into(), x, z: 0., yaw: 0., scale: 1., born: 0 });
        village.growth.insert(id, progress);
    }
    let mut tray = Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(0), down: true, ..default() };
    tray.growth = Some(([0., 0.], 1.));
    tray.follow_growth(&village);
    tray.tending.as_mut().unwrap().refresh(&village);
    assert!(tray::hint(&tray).contains("10%"));
    tray.growth = Some(([4., 0.], 1.));
    tray.follow_growth(&village);
    tray.tending.as_mut().unwrap().refresh(&village);
    assert!(tray::hint(&tray).contains("35%"));
    tray.reset();
    village.growth.remove(&2);
    tray.tending.as_mut().unwrap().refresh(&village);
    assert!(tray::hint(&tray).contains("35%"));
    village.growth.remove(&3);
    tray.tending.as_mut().unwrap().refresh(&village);
    assert_eq!(tray::hint(&tray), "Fully grown here");
    tray.interrupt();
    assert!(tray.tending.is_none() && !tray::hint(&tray).contains("grown"));
}

#[test]
fn a_queued_grow_swipe_counts_both_ends_and_finishes_passively() {
    let mut world = island_world();
    let fern = FLORA.iter().position(|&k| k == "woodland_fern").unwrap() + 1;
    let mut tray = Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(fern), radius: 0.75, ..default() };
    let mut sites = (83..=110).flat_map(|x| (189..=201).map(move |z| Vec3::new(x as f32, 0., z as f32))).filter(|p| {
        let marker = Piece { kind: "wind_chime_arch".into(), x: p.x, z: p.z, yaw: 0., scale: 1., born: 0 };
        world.preview_piece(&marker, None).is_ok() && world.terrain().unwrap().walkable(p.x, p.z)
    });
    let start = sites.next().unwrap();
    let end = sites.find(|p| p.distance(start) > 2.).unwrap();
    tray.queued = Some((start, false));
    tray.release = Some(end);
    let actions = tray.actions(&world);
    assert_eq!(actions.len(), 2);
    assert!(!tray.down && tray.growth.is_none());
    for action in actions {
        let Shape::Grow { center, radius, .. } = action else { panic!() };
        let old = world.shape_island(action).unwrap();
        tray.planted(&world.village_snapshot(), &old, (center, radius));
        tray.record(old);
    }
    assert_eq!(tray.undo.len(), 1);
    assert_eq!(advance_grow(&mut tray, &mut world, 32.), "Planted 2 / Fully grown here");
    tray.act(Action::Cancel);
    assert!(!tray.open && tray.tending.is_none());
}

#[test]
fn grow_keeps_real_rejections_and_water_guidance() {
    let lotus = FLORA.iter().position(|&k| k == "lotus_pad_bloom").unwrap() + 1;
    let mut tray = Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(lotus), down: true, ..default() };
    tray.growth = Some(([0., 0.], 1.));
    tray.rejected("Needs open, suitable ground");
    tray.follow_growth(&Village::default());
    assert_eq!(tray::hint(&tray), "Try open water away from other plants");
    tray.rejected("Put down the held object first");
    tray.follow_growth(&Village::default());
    assert_eq!(tray::hint(&tray), "Put down the held object first");
    assert!(tray.tending.is_none());
    tray.act(Action::Tool(Tool::Grow(0)));
    tray.rejected("Needs open, suitable ground");
    assert_eq!(tray::hint(&tray), "Needs open, suitable ground");
}

fn left_edge(w: &mut World, down: bool) {
    use bevy::input::{mouse::MouseButtonInput, ButtonState};
    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    let button = MouseButton::Left;
    let state = if down {
        mouse.press(button);
        ButtonState::Pressed
    } else {
        mouse.release(button);
        ButtonState::Released
    };
    w.write_message(bevy::window::WindowEvent::MouseButtonInput(MouseButtonInput { window, button, state }));
}

fn shift_edge(w: &mut World, down: bool) {
    use bevy::input::{
        keyboard::{Key, KeyboardInput, NativeKey},
        ButtonState,
    };
    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
    let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
    let key_code = KeyCode::ShiftRight;
    let state = if down {
        keys.press(key_code);
        ButtonState::Pressed
    } else {
        keys.release(key_code);
        ButtonState::Released
    };
    w.write_message(bevy::window::WindowEvent::KeyboardInput(KeyboardInput {
        key_code,
        logical_key: Key::Unidentified(NativeKey::Unidentified),
        state,
        text: None,
        repeat: false,
        window,
    }));
}

fn tap_then_change_shift(app: &mut App, world: &mut HeadlessWorld, shift: bool) {
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    assert_eq!(w.resource::<ButtonInput<KeyCode>>().pressed(KeyCode::ShiftRight), shift);
    left_edge(w, true);
    left_edge(w, false);
    shift_edge(w, !shift);
    app.update();
    let mut tray = app.world_mut().resource_mut::<Tray>();
    assert_eq!(tray.queued.unwrap().1, shift);
    for action in tray.actions(world) {
        tray.record(world.shape_island(action).unwrap());
    }
    assert!(!tray.down && tray.growth.is_none() && tray.actions(world).is_empty());
}

#[test]
fn quick_grow_taps_tend_uproot_and_replant_at_the_pressed_root() {
    let mut world = island_world();
    let (mut tray, oak, at) = plant_clear(&mut world, "hearth_oak");
    tray.interrupt();
    tray.grid = true;
    let mut app = path_app(at.x, true);
    let w = app.world_mut();
    *w.query_filtered::<&mut GlobalTransform, With<Camera3d>>().single_mut(w).unwrap() =
        GlobalTransform::from(Transform::from_translation(at + Vec3::Y * 80.).looking_at(at, Vec3::NEG_Z));
    w.insert_resource(tray);
    let before = world.village_snapshot();
    tap_then_change_shift(&mut app, &mut world, false);
    assert_eq!(world.village_snapshot().revision, before.revision);
    assert!(app.world().resource::<Tray>().tend_only);
    tap_then_change_shift(&mut app, &mut world, true);
    assert!(!world.village_snapshot().pieces.contains_key(&oak));
    tap_then_change_shift(&mut app, &mut world, false);
    let v = world.village_snapshot();
    let tree = &v.pieces[&v.latest()];
    assert_eq!((tree.kind.as_str(), tree.x, tree.z), ("hearth_oak", at.x, at.z));
    assert_eq!(app.world().resource::<Tray>().undo.len(), 3);
}

#[test]
fn quick_path_taps_lay_and_erase_without_switching_the_selected_finish() {
    let mut world = island_world();
    let mut app = path_app(86., true);
    let tile = alife_world::shaping::at(86., 195.);
    for shift in [false, true] {
        tap_then_change_shift(&mut app, &mut world, shift);
        assert_eq!(world.village_snapshot().terrain.finish.get(&tile).copied(), (!shift).then_some(1));
        assert_eq!(app.world().resource::<Tray>().tool, Tool::Brush(Brush::Soil));
    }
}

#[test]
fn grow_and_paths_keep_the_held_tool_and_stop_at_button_up() {
    use bevy::window::{CursorMoved, WindowEvent};
    let world = island_world();
    for tab in [Tab::Grow, Tab::Paths] {
        for queued in [false, true] {
            let mut app = path_app(86., true);
            let w = app.world_mut();
            let mut tray = w.resource_mut::<Tray>();
            tray.act(Action::Tab(tab));
            tray.grid = true;
            shift_edge(w, true);
            left_edge(w, true);
            shift_edge(w, false);
            app.update();
            let w = app.world_mut();
            let mut batch = Vec::new();
            if !queued {
                batch.extend(w.resource_mut::<Tray>().actions(&world));
            }
            // One genuine unshifted hold while the start may still be queued.
            w.resource_mut::<ButtonInput<MouseButton>>().clear();
            app.update();
            let w = app.world_mut();
            let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
            let start = win.cursor_position().unwrap();
            let end = start + Vec2::X * 85.;
            let after = end + Vec2::X * 100.;
            win.set_cursor_position(Some(after));
            let moved = |from, position| {
                WindowEvent::CursorMoved(CursorMoved { window, position, delta: Some(position - from) })
            };
            w.write_message(moved(start, end));
            shift_edge(w, true);
            left_edge(w, false);
            w.write_message(moved(end, after));
            app.update();
            let mut tray = app.world_mut().resource_mut::<Tray>();
            let to = tray.release.unwrap().xz();
            assert!(to.x > 90. && to.x < 95. && to == to.round());
            batch.extend(tray.actions(&world));
            let endpoint = match (tab, batch.as_slice()) {
                (Tab::Grow, [Shape::Grow { erase: true, .. }, Shape::Grow { erase: false, center, .. }]) => center,
                (
                    Tab::Paths,
                    [Shape::Path { tool: Brush::Restore, .. }, Shape::Path { tool: Brush::Soil, end, .. }],
                ) => end,
                _ => panic!("unexpected {tab:?} drag, queued={queued}, {batch:?}"),
            };
            assert_eq!(*endpoint, to.to_array());
            assert!(!tray.down && tray.growth.is_none() && tray.actions(&world).is_empty());
        }
    }
}

#[test]
fn a_move_only_after_release_never_extends_a_queued_stroke() {
    use bevy::window::{CursorMoved, WindowEvent};
    let world = island_world();
    for tab in [Tab::Grow, Tab::Paths] {
        for delta in [Some(Vec2::X * 100.), None] {
            let mut app = path_app(86., true);
            app.world_mut().resource_mut::<Tray>().act(Action::Tab(tab));
            left_edge(app.world_mut(), true);
            app.update();
            let w = app.world_mut();
            w.resource_mut::<ButtonInput<MouseButton>>().clear();
            left_edge(w, false);
            let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
            let position = win.cursor_position().unwrap() + Vec2::X * 100.;
            win.set_cursor_position(Some(position));
            w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position, delta }));
            app.update();
            let mut tray = app.world_mut().resource_mut::<Tray>();
            assert!(tray.release.is_none());
            assert_eq!(tray.actions(&world).len(), 1);
        }
    }
}

#[test]
fn worker_gap_keeps_both_path_ends_shift_and_one_undo() {
    let mut app = path_app(86., true);
    let mut world = island_world();
    let before = world.village_snapshot();
    for shift in [false, true] {
        let w = app.world_mut();
        w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(Vec2::new(640., 360.)));
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        if shift {
            w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftRight);
        }
        app.update();
        let w = app.world_mut();
        let start = w.resource::<Tray>().queued.unwrap().0;
        assert!((start.x - 86.).abs() < 0.01);
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.clear_just_pressed(MouseButton::Left);
        mouse.release(MouseButton::Left);
        w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(Vec2::new(725., 360.)));
        app.update();
        let mut tray = app.world_mut().resource_mut::<Tray>();
        let end = tray.release.expect("worker still owns the world");
        assert!(end.x > 91.);
        let batch = tray.actions(&world);
        let brush = if shift { Brush::Restore } else { Brush::Soil };
        let [Shape::Path { tool, start: from, end: to, radius }] = batch.as_slice() else {
            panic!("expected one swept path segment, got {batch:?}");
        };
        assert_eq!((*tool, *from, *to, *radius), (brush, start.xz().to_array(), end.xz().to_array(), tray.radius));
        let revision = world.village_snapshot().revision;
        for action in batch {
            tray.record(world.shape_island(action).unwrap());
        }
        assert_eq!(world.village_snapshot().revision, revision + 1);
        assert!(tray.actions(&world).is_empty(), "replayed a completed drag");
        assert_eq!(tray.undo.len(), if shift { 2 } else { 1 });
        let village = world.village_snapshot();
        for x in 86..=91 {
            let tile = alife_world::shaping::at(x as f32, 195.);
            assert_eq!(village.terrain.finish.get(&tile).copied(), (!shift).then_some(1));
        }
    }
    let mut tray = app.world_mut().resource_mut::<Tray>();
    world.restore_village(tray.undo.pop().unwrap()).unwrap();
    assert_eq!(world.village_snapshot().terrain.finish.get(&alife_world::shaping::at(89., 195.)), Some(&1));
    world.restore_village(tray.undo.pop().unwrap()).unwrap();
    assert_eq!(world.village_snapshot().terrain.finish, before.terrain.finish);
}

#[test]
fn the_eraser_card_and_shift_remove_only_paths_but_sculpt_restores_land() {
    let scene = island_world();
    let at = Vec3::new(91., 1., 195.);
    let mut t = Tray { open: true, ..default() };
    t.act(Action::Tab(Tab::Paths));
    for (card, shift) in [(Brush::Stone, true), (Brush::Restore, false), (Brush::Restore, true)] {
        t.act(Action::Tool(Tool::Brush(card)));
        t.queued = Some((at, shift));
        assert!(matches!(t.actions(&scene).as_slice(),
            [Shape::Path { tool: Brush::Restore, start, end, .. }] if start == end));
    }
    t.act(Action::Tab(Tab::Sculpt));
    t.act(Action::Tool(Tool::Brush(Brush::Restore)));
    t.queued = Some((at, false));
    assert!(matches!(t.actions(&scene).as_slice(), [Shape::Paint { tool: Brush::Restore, .. }]));
}

#[test]
fn shift_only_erases_finishes_or_uses_an_explicit_sculpt_pair() {
    use alife_world::shaping::Brush::*;
    for (a, b) in [(Raise, Lower), (Scoop, Pour), (Water, Drain)] {
        assert_eq!(Tool::Brush(a).modified(true), Tool::Brush(b));
        assert_eq!(Tool::Brush(b).modified(true), Tool::Brush(a));
    }
    assert_eq!(Tool::Brush(Spring).modified(true), Tool::Brush(Drain));
    for selected in [Level, Smooth, Terrace, Ramp, Restore] {
        assert_eq!(Tool::Brush(selected).modified(true), Tool::Brush(selected));
    }
    for path in [Soil, Stone, Sand, Grass] {
        assert_eq!(Tool::Brush(path).modified(true), Tool::Brush(Restore));
    }
}

pub(super) fn oblique_brush_app(scene: &HeadlessWorld, hit: Vec3, sculpt: Option<Brush>) -> App {
    let terrain = scene.terrain().unwrap();
    let eye = Vec3::new(89., terrain.surface().bed_height(89., 193.).unwrap(), 193.) + Vec3::new(0.2, 15., 11.);
    let pose = Transform::from_translation(eye).looking_at(hit, Vec3::Y);
    let mut app = path_app(hit.x, true);
    let w = app.world_mut();
    w.insert_resource(creature_grounding::SelectedTerrain(terrain.clone()));
    *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
        GlobalTransform::from(pose);
    if let Some(brush) = sculpt {
        let mut t = w.resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Tool(Tool::Brush(brush)));
    }
    app
}

#[test]
fn grid_brush_uses_the_snapped_slope_for_the_clay_hand_and_stroke() {
    let mut scene = island_world();
    scene
        .shape_island(Shape::Paint {
            tool: Brush::Raise,
            center: [91., 191.],
            radius: 1.4,
            strength: 0.45,
            softness: 0.65,
            target: 0.,
        })
        .unwrap();
    let terrain = scene.terrain().unwrap();
    let ground = |x, z| Vec3::new(x, terrain.surface().bed_height(x, z).unwrap(), z);
    let hit = ground(91.44, 191.44);
    let snapped = ground(91., 191.);
    assert!((hit.y - snapped.y).abs() > 0.08);
    for tab in [Tab::Sculpt, Tab::Paths] {
        let mut app = oblique_brush_app(&scene, hit, (tab == Tab::Sculpt).then_some(Brush::Scoop));
        let w = app.world_mut();
        w.resource_mut::<Tray>().act(Action::Grid);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        app.update();
        let mut t = app.world_mut().resource_mut::<Tray>();
        assert_eq!(t.pointer, Some(snapped));
        if tab == Tab::Sculpt {
            assert_eq!(t.hand_pose().unwrap().0, snapped + Vec3::Y * 2.);
        }
        let batch = t.actions(&scene);
        match batch.as_slice() {
            [Shape::Paint { tool: Brush::Scoop, center, radius, target, .. }] if tab == Tab::Sculpt => {
                assert_eq!((*center, *radius, *target), ([91., 191.], 1.4, snapped.y));
            }
            [Shape::Path { start, end, radius, .. }] if tab == Tab::Paths => {
                assert_eq!((*start, *end, *radius), ([91., 191.], [91., 191.], 1.4));
            }
            _ => panic!("unexpected brush stroke {batch:?}"),
        }
    }
}

#[test]
fn releasing_a_stationary_scoop_cannot_pour_the_clay_back_as_the_ground_sinks() {
    use bevy::input::{mouse::MouseButtonInput, ButtonState};
    use bevy::window::WindowEvent;

    // The camera, brushed spot and path width from the garden walkthrough.
    let mut scene = island_world();
    scene.shape_island(Shape::Path { tool: Brush::Soil, start: [86., 195.], end: [92., 195.], radius: 1.4 }).unwrap();
    let mut app = path_app(88., true);
    let w = app.world_mut();
    let ground = |x, z| Vec3::new(x, scene.terrain().unwrap().surface().height(x, z).unwrap(), z);
    let eye = ground(89., 193.) + Vec3::new(0.2, 15., 11.);
    let pose = Transform::from_translation(eye).looking_at(ground(88., 195.), Vec3::Y);
    *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
        GlobalTransform::from(pose);
    w.insert_resource(creature_grounding::SelectedTerrain(scene.terrain().unwrap().clone()));
    let mut t = w.resource_mut::<Tray>();
    t.act(Action::Tab(Tab::Sculpt));
    t.act(Action::Tool(Tool::Brush(Brush::Pour)));
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    let w = app.world_mut();
    let mut t = w.resource_mut::<Tray>();
    let first = t.actions(&scene);
    assert!(matches!(first.as_slice(), [Shape::Paint { tool: Brush::Scoop, .. }]));
    for action in first {
        t.record(scene.shape_island(action).unwrap());
    }
    let start = t.last.unwrap();
    let load = scene.village_snapshot().clay;
    assert!(load > 0.1);

    // Publish the changed bed before button-up. The cursor hasn't moved,
    // but the ray now reaches the lower surface further from the camera.
    w.insert_resource(creature_grounding::SelectedTerrain(scene.terrain().unwrap().clone()));
    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
    w.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::ShiftLeft);
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.clear();
    mouse.release(MouseButton::Left);
    w.write_message(WindowEvent::MouseButtonInput(MouseButtonInput {
        window,
        button: MouseButton::Left,
        state: ButtonState::Released,
    }));
    app.update();
    let mut t = app.world_mut().resource_mut::<Tray>();
    let extra = t.actions(&scene);
    let count = extra.len();
    for action in extra {
        scene.shape_island(action).unwrap();
    }
    assert_eq!(scene.village_snapshot().clay, load, "button-up added {count} edits, {start:?} to {:?}", t.pointer);
    assert_eq!(count, 0);
}

#[test]
fn releasing_shift_then_mouse_before_moving_cannot_extend_a_sculpt_stroke() {
    use bevy::input::{mouse::MouseButtonInput, ButtonState};
    use bevy::window::{CursorMoved, WindowEvent};

    let scene = island_world();
    for queued in [false, true] {
        let mut app = path_app(92., true);
        let w = app.world_mut();
        let mut t = w.resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Tool(Tool::Brush(Brush::Raise)));
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        app.update();
        let w = app.world_mut();
        let mut batch = Vec::new();
        if !queued {
            batch.extend(w.resource_mut::<Tray>().actions(&scene));
        }
        let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
        let start = win.cursor_position().unwrap();
        let position = start + Vec2::X * 100.;
        win.set_cursor_position(Some(position));
        w.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::ShiftLeft);
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.clear();
        mouse.release(MouseButton::Left);
        w.write_message(WindowEvent::MouseButtonInput(MouseButtonInput {
            window,
            button: MouseButton::Left,
            state: ButtonState::Released,
        }));
        w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position, delta: Some(position - start) }));
        app.update();
        batch.extend(app.world_mut().resource_mut::<Tray>().actions(&scene));
        assert!(matches!(batch.as_slice(), [Shape::Paint { tool: Brush::Lower, .. }]));
    }
}

#[test]
fn coalesced_sculpt_tap_uses_shift_at_button_down_and_undo_cancels_the_queue() {
    use bevy::input::{
        keyboard::{Key, KeyboardInput, NativeKey},
        mouse::MouseButtonInput,
        ButtonState,
    };
    use bevy::window::WindowEvent;

    let scene = island_world();
    for cancel in [false, true] {
        let mut app = path_app(86., true);
        let w = app.world_mut();
        let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
        let mut t = w.resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Tool(Tool::Brush(Brush::Pour)));
        let button =
            |state| WindowEvent::MouseButtonInput(MouseButtonInput { button: MouseButton::Left, state, window });
        w.write_message(button(ButtonState::Pressed));
        w.write_message(button(ButtonState::Released));
        // Shift was down for both edges and released before the next frame.
        w.write_message(WindowEvent::KeyboardInput(KeyboardInput {
            key_code: KeyCode::ShiftRight,
            logical_key: Key::Unidentified(NativeKey::Unidentified),
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window,
        }));
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.press(MouseButton::Left);
        mouse.release(MouseButton::Left);
        app.update();
        assert!(app.world().resource::<Tray>().queued.unwrap().1);
        if cancel {
            let w = app.world_mut();
            w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
            let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::ControlLeft);
            keys.press(KeyCode::KeyZ);
            app.update();
        }
        let mut t = app.world_mut().resource_mut::<Tray>();
        let batch = t.actions(&scene);
        if cancel {
            assert_eq!(t.history.pop_front(), Some(HistoryRequest::CancelPreview));
            assert!(batch.is_empty());
        } else {
            assert!(matches!(batch.as_slice(), [Shape::Paint { tool: Brush::Scoop, .. }]));
        }
        assert!(t.actions(&scene).is_empty());
    }
}

#[test]
fn switching_back_to_pour_on_a_paved_slope_keeps_one_undo_across_worker_handoff() {
    let mut scene = island_world();
    let start = [91., 191.];
    let end = [90., 191.];
    scene
        .shape_island(Shape::Paint {
            tool: Brush::Raise,
            center: start,
            radius: 2.,
            strength: 0.8,
            softness: 0.9,
            target: 0.,
        })
        .unwrap();
    scene.shape_island(Shape::Path { tool: Brush::Soil, start, end, radius: 1.4 }).unwrap();
    let before = scene.village_snapshot();
    let tile = alife_world::shaping::at(start[0], start[1]);
    assert_eq!(before.terrain.finish.get(&tile), Some(&1));
    assert!(before.terrain.heights.contains_key(&tile));
    let mut reference = None;
    for early in [true, false] {
        let mut world = scene.clone();
        let mut app = path_app(start[0], true);
        let point = |w: &mut World, [x, z]: [f32; 2]| {
            let camera = Transform::from_xyz(x, 80., z).looking_at(Vec3::new(x, 0., z), Vec3::NEG_Z);
            *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
                GlobalTransform::from(camera);
        };
        let w = app.world_mut();
        let mut t = w.resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Tool(Tool::Brush(Brush::Pour)));
        t.grid = true;
        t.radius = 2.;
        point(w, start);
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        app.update();

        let mut tools = Vec::new();
        let mut apply = |t: &mut Tray, world: &mut HeadlessWorld| {
            for action in t.actions(world) {
                let Shape::Paint { tool, .. } = &action else { panic!("expected clay stroke") };
                tools.push(*tool);
                let old = world.shape_island(action).unwrap();
                let new = world.village_snapshot();
                assert_eq!(new.terrain.finish, before.terrain.finish);
                assert!(if tools.len() == 1 { new.clay > old.clay } else { new.clay < old.clay });
                t.record(old);
            }
        };
        if early {
            apply(&mut app.world_mut().resource_mut::<Tray>(), &mut world);
        }
        let w = app.world_mut();
        w.resource_mut::<ButtonInput<MouseButton>>().clear_just_pressed(MouseButton::Left);
        w.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::ShiftLeft);
        point(w, end);
        app.update();
        // No raw edge events. Use the last held sample, even if Shift has
        // been pressed again by the time the worker drains both endpoints.
        let w = app.world_mut();
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
        app.update();
        let mut t = app.world_mut().resource_mut::<Tray>();
        apply(&mut t, &mut world);
        assert_eq!(tools, [Brush::Scoop, Brush::Pour]);
        assert!(t.actions(&world).is_empty());
        let after = world.village_snapshot();
        assert_ne!(after.terrain.heights, before.terrain.heights);
        let profile = (after.terrain.clone(), after.clay);
        assert_eq!(reference.get_or_insert_with(|| profile.clone()), &profile);
        assert_eq!(t.undo.len(), 1);
        t.act(Action::Undo);
        let request = t.history.pop_front().unwrap();
        t.step_history(request, after, |v| world.restore_village(v));
        let restored = world.village_snapshot();
        assert_eq!(restored.terrain, before.terrain);
        assert_eq!(restored.water, before.water);
        assert_eq!(restored.clay, before.clay);
        assert!(t.undo.is_empty() && t.actions(&world).is_empty());
    }
}

#[test]
fn queued_strokes_stop_at_a_batched_tab_crossing_or_window_exit() {
    use bevy::window::{CursorEntered, CursorLeft, CursorMoved, WindowEvent};
    let world = island_world();
    for tab in [Tab::Paths, Tab::Sculpt, Tab::Grow] {
        for (leave, on_press) in [(false, false), (true, false), (false, true)] {
            let mut app = path_app(86., true);
            let w = app.world_mut();
            w.resource_mut::<Tray>().act(Action::Tab(tab));
            // While the worker has the world, the trip out and back can
            // arrive in the same batch as either end of a drag.
            left_edge(w, true);
            if !on_press {
                app.update();
                app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
            }
            let w = app.world_mut();
            let tray = w.resource::<Tray>();
            let build = tray::layout(tray, Vec2::new(1280., 720.))
                .into_iter()
                .find(|tile| tile.action == Some(Action::Tab(Tab::Build)))
                .unwrap()
                .rect
                .center();
            let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
            let start = win.cursor_position().unwrap();
            let end = start + Vec2::X * 85.;
            win.set_cursor_position(Some(end));
            let moved = |position, delta| WindowEvent::CursorMoved(CursorMoved { window, position, delta });
            if leave {
                w.write_message(WindowEvent::CursorLeft(CursorLeft { window }));
                w.write_message(WindowEvent::CursorEntered(CursorEntered { window }));
                w.write_message(moved(end, None));
            } else {
                w.write_message(moved(build, Some(build - start)));
                w.write_message(moved(end, Some(end - build)));
            }
            if on_press {
                app.update();
                app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
            }
            left_edge(app.world_mut(), false);
            app.update();

            let mut t = app.world_mut().resource_mut::<Tray>();
            let origin = t.queued.unwrap().0.xz().to_array();
            assert!((origin[0] - 86.).abs() < 0.01);
            let batch = t.actions(&world);
            match (tab, batch.as_slice()) {
                (Tab::Paths, [Shape::Path { start, end, .. }]) => assert_eq!((*start, *end), (origin, origin)),
                (Tab::Sculpt, [Shape::Paint { center, .. }]) | (Tab::Grow, [Shape::Grow { center, .. }]) => {
                    assert_eq!(*center, origin);
                }
                _ => panic!("expected only the initial {tab:?} dab, leave={leave}, got {batch:?}"),
            }
            assert_eq!(t.tab, tab);
            assert!(!t.down && t.growth.is_none() && t.history.is_empty() && t.actions(&world).is_empty());
        }
    }
}

#[test]
fn held_path_crossing_the_hud_between_updates_stops_without_clicking_pause() {
    use bevy::window::{CursorMoved, WindowEvent};
    let mut scene = island_world();
    let before = scene.village_snapshot();
    let (mut app, _, pause) = shaper_hud(status_hud::Control::Pause);
    let start = Vec2::new(640., 360.);
    hud_drag(&mut app, start, start, false);
    let w = app.world_mut();
    let mut t = w.resource_mut::<Tray>();
    let dab = t.actions(&scene).pop().unwrap();
    t.record(scene.shape_island(dab).unwrap());
    assert!(t.down && t.stroke);

    let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
    let end = start + Vec2::X * 100.;
    win.set_cursor_position(Some(end));
    for (from, position) in [(start, pause), (pause, end)] {
        w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position, delta: Some(position - from) }));
    }
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left));
    assert_eq!(w.resource::<status_hud::HudInput>().action, None);
    let mut t = w.resource_mut::<Tray>();
    assert!(!t.down && !t.stroke && t.last.is_none());
    assert!(t.actions(&scene).is_empty());
    assert_eq!(t.undo.len(), 1);
    scene.restore_village(t.undo.pop().unwrap()).unwrap();
    assert_eq!(scene.village_snapshot().terrain.finish, before.terrain.finish);
}

#[test]
fn path_crossings_outside_the_hold_preserve_the_swept_segment() {
    use bevy::window::{CursorMoved, WindowEvent};
    let mut app = path_app(86., true);
    let w = app.world_mut();
    let (window, win) = w.query::<(Entity, &Window)>().single(w).unwrap();
    let start = win.cursor_position().unwrap();
    let end = start + Vec2::X * 85.;
    let card = Vec2::new(640., 600.);
    let moved =
        |from, position| WindowEvent::CursorMoved(CursorMoved { window, position, delta: Some(position - from) });
    w.write_message(moved(start, card));
    w.write_message(moved(card, start));
    left_edge(w, true);
    app.update();
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    w.write_message(moved(start, end));
    left_edge(w, false);
    w.write_message(moved(end, card));
    w.write_message(moved(card, start));
    app.update();

    let mut world = island_world();
    let mut t = app.world_mut().resource_mut::<Tray>();
    let batch = t.actions(&world);
    assert!(matches!(batch.as_slice(), [Shape::Path { start, end, .. }] if end[0] > start[0] + 5.));
    for action in batch {
        t.record(world.shape_island(action).unwrap());
    }
    assert_eq!(t.undo.len(), 1);
    assert_eq!(world.village_snapshot().terrain.finish.get(&alife_world::shaping::at(89., 195.)), Some(&1));
}

#[test]
fn crossing_the_tray_stops_paint_until_a_new_press() {
    let mut app = path_app(92., true);
    let w = app.world_mut();
    let mut tray = w.resource_mut::<Tray>();
    tray.down = true;
    tray.last = Some(Vec3::new(86., 0., 195.));
    tray.stroke = true;
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.press(MouseButton::Left);
    mouse.clear_just_pressed(MouseButton::Left);
    for y in [600., 360.] {
        let w = app.world_mut();
        w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(Vec2::new(640., y)));
        app.update();
        let tray = app.world().resource::<Tray>();
        assert!(!tray.down && !tray.stroke && tray.last.is_none());
        assert!(tray.queued.is_none() && tray.release.is_none());
    }
}

#[test]
fn undo_while_the_worker_owns_the_world_cancels_the_new_path_only() {
    let mut app = path_app(86., true);
    let mut world = island_world();
    let before = world.village_snapshot();
    {
        let mut tray = app.world_mut().resource_mut::<Tray>();
        tray.queued = Some((Vec3::new(92., 0., 195.), false));
        for action in tray.actions(&world) {
            tray.record(world.shape_island(action).unwrap());
        }
    }
    let first = world.village_snapshot();
    assert_ne!(first.terrain.finish, before.terrain.finish);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    assert!(app.world().resource::<Tray>().queued.is_some());
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
    let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
    keys.press(KeyCode::ControlLeft);
    keys.press(KeyCode::KeyZ);
    app.update();
    let mut tray = app.world_mut().resource_mut::<Tray>();
    assert!(tray.actions(&world).is_empty());
    let request = tray.history.pop_front().unwrap();
    assert_eq!(
        tray.step_history(request, world.village_snapshot(), |v| world.restore_village(v)),
        "Unfinished edit cancelled."
    );
    assert_eq!(world.village_snapshot().terrain.finish, first.terrain.finish);
    assert_eq!((tray.undo.len(), tray.redo.len()), (1, 0));

    // Delayed presses don't overwrite one another. A blocked restore consumes
    // neither the old village nor the player's chance to try again.
    tray.act(Action::Undo);
    tray.act(Action::Undo);
    tray.act(Action::Redo);
    let request = tray.history.pop_front().unwrap();
    assert_eq!(tray.step_history(request, world.village_snapshot(), |_| Err("blocked")), "blocked");
    for expected in [before, first] {
        let request = tray.history.pop_front().unwrap();
        tray.step_history(request, world.village_snapshot(), |v| world.restore_village(v));
        assert_eq!(world.village_snapshot().terrain.finish, expected.terrain.finish);
    }
    assert!(tray.history.is_empty());
}

#[test]
fn ramp_waits_for_a_second_distinct_tap_and_keeps_the_grid_height() {
    let scene = island_world();
    let surface = scene.terrain().unwrap().surface();
    let mut tray = Tray { open: true, grid: true, ..default() };
    tray.act(Action::Tab(Tab::Sculpt));
    tray.act(Action::Tool(Tool::Brush(Brush::Ramp)));
    let start = tray.surface_point(surface, Vec3::new(90.8, 100., 191.3));
    let end = tray.surface_point(surface, Vec3::new(85.3, -100., 190.6));
    assert_eq!(start.xz(), Vec2::new(91., 191.));
    assert_eq!(end.xz(), Vec2::new(85., 191.));
    assert_eq!(start.y, surface.bed_height(91., 191.).unwrap());
    assert_eq!(end.y, surface.bed_height(85., 191.).unwrap());
    assert!(tray::hint(&tray).contains("Click where"));
    // Presses queued while a tick is in flight have already been released.
    for _ in 0..2 {
        tray.queued = Some((start, false));
        assert!(tray.actions(&scene).is_empty());
        assert_eq!(tray.ramp, Some(start));
        assert!(tray.undo.is_empty());
        assert!(tray::hint(&tray).contains("other end"));
    }
    tray.act(Action::Radius(1.));
    tray.aim(&scene, end, false, false);
    assert!(tray::hint(&tray).contains("Click to finish"));
    tray.queued = Some((end, true));
    let batch = tray.actions(&scene);
    let [Shape::Ramp { start: from, end: to, radius, softness }] = batch.as_slice() else {
        panic!("expected one continuous ramp, got {batch:?}");
    };
    assert_eq!((*from, *to), (start.xz().to_array(), end.xz().to_array()));
    assert_eq!((*radius, *softness), (tray.radius, tray.soft));
    assert!(!tray.down && tray.actions(&scene).is_empty());
    tray.act(Action::Tool(Tool::Brush(Brush::Level)));
    let point = tray.surface_point(surface, Vec3::new(90.8, 100., 191.3));
    assert_eq!(point, start);
    assert!(tray.ramp.is_none());
}

#[test]
fn cancelling_a_ramp_preserves_the_last_edit_and_keeps_the_tray_open() {
    let world = island_world();
    let mut t = Tray { open: true, tab: Tab::Sculpt, tool: Tool::Brush(Brush::Ramp), ..default() };
    t.undo.push(world.village_snapshot());
    for action in [Action::Cancel, Action::Undo] {
        t.queued = Some((Vec3::X, false));
        assert!(t.actions(&world).is_empty());
        t.act(action);
        if action == Action::Undo {
            assert_eq!(t.history.pop_front(), Some(HistoryRequest::CancelPreview));
        }
        assert!(t.ramp.is_none() && t.open && t.undo.len() == 1);
        assert!(tray::hint(&t).contains("Click where"));
    }
}

#[test]
fn focus_loss_discards_delayed_edits_and_ramp_anchor() {
    let mut app = path_app(92., false);
    let mut tray = app.world_mut().resource_mut::<Tray>();
    tray.down = true;
    tray.queued = Some((Vec3::ONE, false));
    tray.release = Some(Vec3::X);
    tray.ramp = Some(Vec3::ZERO);
    tray.history.push_back(HistoryRequest::Undo);
    app.update();
    let tray = app.world().resource::<Tray>();
    assert!(tray.open && !tray.down && tray.ramp.is_none() && tray.history.is_empty());
    assert!(tray.queued.is_none() && tray.release.is_none());
}

#[test]
fn opening_shaper_interrupts_an_orchard_glide() {
    let mut app = app();
    let focus = care_dock::HandFocus::bed(VoxelTileCoord::new(98, 182));
    app.init_resource::<care_dock::State>();
    let mut dock = app.world_mut().resource_mut::<care_dock::State>();
    dock.hand_focus = Some(focus);
    dock.framing = Some((focus, 0.3));
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F9);
    app.update();
    assert!(app.world().resource::<Tray>().open);
    let dock = app.world().resource::<care_dock::State>();
    assert!(dock.hand_focus.is_none() && dock.framing.is_none());
}

#[test]
fn abandoning_a_move_never_arms_a_duplicate() {
    let world = island_world();
    let village = world.village_snapshot();
    let (&id, p) = village.pieces.iter().find(|(_, p)| !p.plant()).unwrap();
    for action in [Action::Cancel, Action::Toggle, Action::Undo, Action::Redo] {
        let mut tray = Tray { open: true, tool: Tool::Move, ..default() };
        tray.aim(&world, Vec3::new(p.x, 0., p.z), true, false);
        assert_eq!(tray.picked, Some(id));
        tray.act(action);
        if !tray.open {
            tray.act(Action::Toggle);
        }
        assert_eq!(tray.tool, Tool::Move);
        assert!(tray.picked.is_none() && tray.preview.is_none());
        tray.aim(&world, Vec3::new(60., 0., 160.), true, false);
        assert!(tray.pending.is_none());
    }
}

#[test]
fn closing_disarms_uproot_and_shift_only_erases_the_selected_species() {
    let world = island_world();
    let mut tray = Tray::default();
    tray.act(Action::Toggle);
    tray.act(Action::Tab(Tab::Grow));
    tray.act(Action::Erase);
    let pear = FLORA.iter().position(|&k| k == "lantern_pear_tree").unwrap() + 1;
    tray.act(Action::Tool(Tool::Grow(pear)));
    assert!(tray.erase);
    tray.act(Action::Toggle);
    tray.act(Action::Toggle);
    assert!(!tray.erase);
    for erase in [false, true] {
        tray.reset();
        tray.down = true;
        tray.aim(&world, Vec3::new(89., 0., 195.), true, erase);
        assert_eq!(tray.growth.is_some(), !erase);
        assert!(
            matches!(tray.pending.take(), Some(Shape::Grow { kind, erase: e, .. }) if kind == "lantern_pear_tree" && e == erase)
        );
    }
    tray.act(Action::Tool(Tool::Remove));
    assert_eq!((tray.tab, tray.tool), (Tab::Build, Tool::Remove));
}
