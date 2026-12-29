use super::*;
use std::time::Duration;

fn clock_app(tray: Tray, paused: bool) -> App {
    let mut app = App::new();
    let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
    if paused {
        schedule.pause();
    }
    let mut ux = care_dock::tests::ux();
    ux.settings.paused = paused;
    app.add_message::<bevy::window::WindowEvent>()
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 0.))
        .insert_resource(tray)
        .init_resource::<hearthling::ferracotta::kiln::Kiln>()
        .init_resource::<Time<Real>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<menu::MenuState>()
        .insert_resource(schedule)
        .insert_resource(ux)
        .insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()))
        .add_systems(Update, interrupt.run_if(not(menu::world_input_allowed)))
        .add_systems(Update, input.run_if(menu::world_input_allowed))
        .add_systems(Update, interrupt.run_if(station_open));
    app.world_mut().spawn((Window { focused: true, resolution: (1280, 720).into(), ..default() }, PrimaryWindow));
    app
}

fn step_app(app: &mut App, seconds: f64) {
    if seconds > 0. {
        app.world_mut().resource_mut::<Time<Real>>().advance_by(Duration::from_secs_f64(seconds));
    }
    app.update();
}

fn drain_into(app: &mut App, world: &mut HeadlessWorld) {
    let mut t = app.world_mut().resource_mut::<Tray>();
    for action in t.actions(world) {
        let old = world.shape_island(action).unwrap();
        t.record(old);
    }
    let dt = std::mem::take(&mut t.elapsed);
    let step = t.watch_growth(world);
    if dt > 0. {
        world.advance_shaping(dt, t.firing, t.growth).unwrap();
    }
    if let Some(v) = world.island_dressing_state().and_then(|s| s.village.as_ref()) {
        t.clay = v.clay;
        if let Some(tending) = &mut t.tending {
            tending.finish_growth(v, world, step);
            if tending.landing().is_some() {
                t.handoff = None;
            }
        }
    }
}

fn step_world(app: &mut App, world: &mut HeadlessWorld, seconds: f64) {
    step_app(app, seconds);
    drain_into(app, world);
}

fn set_window_focused(app: &mut App, focused: bool) {
    let w = app.world_mut();
    w.query::<&mut Window>().single_mut(w).unwrap().focused = focused;
}

fn set_cursor(app: &mut App, pos: Option<Vec2>) {
    let w = app.world_mut();
    w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(pos);
}

fn reset_inputs(app: &mut App) {
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
}

fn assert_reanchors_without_catch_up(
    app: &mut App,
    world: &mut HeadlessWorld,
    oak: u64,
    expected: &Arc<Village>,
    gap_secs: f64,
    label: &str,
) -> Arc<Village> {
    step_world(app, world, gap_secs);
    assert_eq!(*world.village_snapshot(), **expected, "{label} caught up inactive gap");
    step_world(app, world, 0.2);
    let next = world.village_snapshot();
    assert!((next.progress(oak) - expected.progress(oak) - 0.2 / 80.).abs() < 1e-5, "{label} did not resume cleanly");
    next
}

fn place_arch(world: &mut HeadlessWorld) -> (u64, Piece) {
    let piece = (83..=94)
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
        .expect("clear wind_chime_arch site");
    world.shape_island(Shape::Place(piece.clone(), None)).unwrap();
    (world.village_snapshot().latest(), piece)
}

#[test]
fn paused_closed_freezes_seedling_and_building_across_save_speed_step_and_continue() {
    let mut world = island_world();
    let (arch, arch_piece) = place_arch(&mut world);
    let (mut tray, oak, _) = plant_clear(&mut world, "hearth_oak");
    tray.reset();
    let mut app = clock_app(tray, true);

    // Visibly open Shaper while paused anchors at 0 then advances smoothly.
    step_world(&mut app, &mut world, 0.);
    let anchored = world.village_snapshot();
    step_world(&mut app, &mut world, 0.2);
    let open_village = world.village_snapshot();
    assert!((open_village.progress(oak) - anchored.progress(oak) - 0.2 / 80.).abs() < 1e-5);
    assert!(
        (open_village.progress(arch) - anchored.progress(arch) - 0.2 / Village::duration(&arch_piece)).abs() < 1e-5
    );

    // Closing Shaper while paused freezes on the closing frame itself.
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    step_world(&mut app, &mut world, 0.2);
    reset_inputs(&mut app);
    assert!(!app.world().resource::<Tray>().active());
    assert!(app.world().resource::<Tray>().last_advance.is_none());
    assert_eq!(*world.village_snapshot(), *open_village);

    // Stay paused across save -> checkpoint windows, speed toggles, and single-step queue.
    for mode in [
        crate::ProductionRunMode::OneX,
        crate::ProductionRunMode::TwoX,
        crate::ProductionRunMode::FourX,
        crate::ProductionRunMode::MaxSpeed,
    ] {
        app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().set_run_mode(mode);
        for _ in 0..4 {
            step_world(&mut app, &mut world, 0.2);
        }
    }
    app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().queue_step();
    step_world(&mut app, &mut world, 0.2);
    assert_eq!(*world.village_snapshot(), *open_village);
    assert_eq!(app.world().resource::<Tray>().elapsed, 0.);

    // Fresh-process Continue / world reload into paused state must not mutate before the player acts.
    {
        let w = app.world_mut();
        w.insert_resource(Tray::default());
        w.resource_mut::<ProductionGpuBrainTickScheduleResource>()
            .reset_after_load(RuntimePlaybackState::Paused, crate::ProductionRunMode::OneX);
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    }
    for _ in 0..8 {
        step_world(&mut app, &mut world, 0.2);
    }
    assert_eq!(*world.village_snapshot(), *open_village);

    // Reopening Shaper while paused must not catch up the inactive gap, then resumes smoothly.
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F9);
    step_world(&mut app, &mut world, 5.0);
    reset_inputs(&mut app);
    assert!(app.world().resource::<Tray>().active());
    assert_eq!(*world.village_snapshot(), *open_village, "reopening Shaper caught up paused time");

    step_world(&mut app, &mut world, 0.2);
    let after_open = world.village_snapshot();
    assert!((after_open.progress(oak) - open_village.progress(oak) - 0.2 / 80.).abs() < 1e-5);
    assert!(
        (after_open.progress(arch) - open_village.progress(arch) - 0.2 / Village::duration(&arch_piece)).abs() < 1e-5
    );

    // Close Shaper, wait paused, then unpause outside Shaper: zero catch-up, then ordinary timing.
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    step_world(&mut app, &mut world, 0.2);
    reset_inputs(&mut app);
    assert_eq!(*world.village_snapshot(), *after_open);
    step_world(&mut app, &mut world, 5.0);
    assert_eq!(*world.village_snapshot(), *after_open);

    app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().toggle_playback();
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
    let resumed = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &after_open, 10.0, "resume from pause");
    assert!((resumed.progress(arch) - after_open.progress(arch) - 0.2 / Village::duration(&arch_piece)).abs() < 1e-5);
}

#[test]
fn right_release_drag_and_all_close_gestures_respect_paused_clock() {
    // 1. Right-press waits for release; right-drag orbits and stays open/active; right-release cancels one step then closes/freezes.
    {
        let mut world = island_world();
        let (mut tray, oak, _) = plant_clear(&mut world, "hearth_oak");
        tray.reset();
        tray.ramp = Some(Vec3::new(92., 1., 195.));
        let mut app = clock_app(tray, true);
        let start = Vec2::new(640., 360.);
        set_cursor(&mut app, Some(start));
        step_world(&mut app, &mut world, 0.);

        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        step_world(&mut app, &mut world, 0.2);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear_just_pressed(MouseButton::Right);
        let after_press = world.village_snapshot();
        assert!(app.world().resource::<Tray>().active() && app.world().resource::<Tray>().right.is_some());
        assert!(after_press.progress(oak) > 0.);

        // Dragging >= 4px and releasing turns camera without cancelling ramp or closing Shaper.
        let dragged = start + Vec2::X * 40.;
        set_cursor(&mut app, Some(dragged));
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        step_world(&mut app, &mut world, 0.2);
        reset_inputs(&mut app);
        let after_drag = world.village_snapshot();
        {
            let mut t = app.world_mut().resource_mut::<Tray>();
            assert!(t.active() && t.ramp.is_some());
            assert_eq!(t.turn_sample(Some(dragged)), Some((start, dragged)));
        }
        assert!((after_drag.progress(oak) - after_press.progress(oak) - 0.2 / 80.).abs() < 1e-5);

        // First stationary right-click release cancels only the ramp and keeps Shaper open.
        set_cursor(&mut app, Some(start));
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        step_world(&mut app, &mut world, 0.2);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear_just_pressed(MouseButton::Right);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        step_world(&mut app, &mut world, 0.2);
        reset_inputs(&mut app);
        let after_cancel_ramp = world.village_snapshot();
        assert!(app.world().resource::<Tray>().active() && app.world().resource::<Tray>().ramp.is_none());
        assert!((after_cancel_ramp.progress(oak) - after_drag.progress(oak) - 0.4 / 80.).abs() < 1e-5);

        // Second stationary right-click: press keeps Shaper open; release closes and freezes on that frame.
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        step_world(&mut app, &mut world, 0.2);
        let before_release = world.village_snapshot();
        assert!(app.world().resource::<Tray>().active());
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear_just_pressed(MouseButton::Right);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        step_app(&mut app, 0.2);
        let t = app.world().resource::<Tray>();
        assert!(!t.active() && t.elapsed == 0. && t.last_advance.is_none());
        drain_into(&mut app, &mut world);
        reset_inputs(&mut app);
        assert_eq!(*world.village_snapshot(), *before_release);

        step_world(&mut app, &mut world, 0.2);
        assert_eq!(*world.village_snapshot(), *before_release);
    }

    // 2. All other close gestures (Esc, F9, X, batched Right click, Left+Right chord) freeze on the closing frame.
    for close in ["Esc", "F9", "RightBatch", "Chord", "X"] {
        let mut world = island_world();
        let (mut tray, oak, _) = plant_clear(&mut world, "hearth_oak");
        tray.reset();
        let mut app = clock_app(tray, true);
        set_cursor(&mut app, Some(Vec2::new(640., 360.)));
        step_world(&mut app, &mut world, 0.);
        step_world(&mut app, &mut world, 0.2);
        let frozen = world.village_snapshot();
        assert!(frozen.progress(oak) > 0.);
        {
            let w = app.world_mut();
            match close {
                "Esc" => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape),
                "F9" => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F9),
                "RightBatch" => {
                    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
                    mouse.press(MouseButton::Right);
                    mouse.release(MouseButton::Right);
                }
                "Chord" => {
                    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
                    mouse.press(MouseButton::Right);
                    mouse.press(MouseButton::Left);
                }
                _ => {
                    let x = tray::layout(w.resource::<Tray>(), Vec2::new(1280., 720.))
                        .into_iter()
                        .find(|b| b.action == Some(Action::Toggle))
                        .unwrap()
                        .rect
                        .center();
                    w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(x));
                    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
                }
            }
        }
        step_app(&mut app, 0.2);
        let t = app.world().resource::<Tray>();
        assert!(!t.active() && t.elapsed == 0. && t.last_advance.is_none(), "{close} left active clock");
        drain_into(&mut app, &mut world);
        reset_inputs(&mut app);
        assert_eq!(*world.village_snapshot(), *frozen, "{close} mutated paused world on close");
        step_world(&mut app, &mut world, 0.2);
        assert_eq!(*world.village_snapshot(), *frozen, "{close} mutated paused world after close");
    }
}

#[test]
fn paused_open_shaper_preserves_tray_hover_passive_holds_worker_gap_and_handoff() {
    let mut world = island_world();
    let (arch, arch_piece) = place_arch(&mut world);
    let (mut tray, oak, at) = plant_clear(&mut world, "hearth_oak");
    tray.reset();
    let mut app = clock_app(tray, true);

    // Park the cursor over the Shaper tray UI (t.block = true), matching garden_shaper::Step::Tend.
    let card = tray::layout(app.world().resource::<Tray>(), Vec2::new(1280., 720.))
        .into_iter()
        .find(|b| b.action == Some(Action::Tab(Tab::Grow)))
        .unwrap()
        .rect
        .center();
    set_cursor(&mut app, Some(card));
    step_world(&mut app, &mut world, 0.);
    let before_passive = world.village_snapshot();
    step_world(&mut app, &mut world, 0.2);
    let after_passive = world.village_snapshot();
    assert!(app.world().resource::<Tray>().captured());
    assert!((after_passive.progress(oak) - before_passive.progress(oak) - 0.2 / 80.).abs() < 1e-5);
    assert!(
        (after_passive.progress(arch) - before_passive.progress(arch) - 0.2 / Village::duration(&arch_piece)).abs()
            < 1e-5
    );

    // Real building and growth holds in paused open Shaper advance at hold rates with no double-counting.
    set_cursor(&mut app, None);
    let before_hold = world.village_snapshot();
    step_app(&mut app, 0.2);
    {
        let mut t = app.world_mut().resource_mut::<Tray>();
        assert!((t.elapsed - 0.2).abs() < 1e-6);
        t.down = true;
        t.firing = Some(arch);
        t.growth = Some(([at.x, at.z], 1.5));
    }
    drain_into(&mut app, &mut world);
    let after_hold = world.village_snapshot();
    assert_eq!(app.world().resource::<Tray>().elapsed, 0.);
    assert!((after_hold.progress(arch) - before_hold.progress(arch) - 0.2 / 2.4).abs() < 1e-5);
    assert!((after_hold.progress(oak) - before_hold.progress(oak) - 0.2 / 1.6).abs() < 1e-5);
    app.world_mut().resource_mut::<Tray>().reset();

    // Multi-frame worker gap accumulates cleanly up to 0.6s, applies queued placement once, and never replays.
    let lamp_site = (83..=110)
        .flat_map(|x| (189..=201).map(move |z| (x, z)))
        .map(|(x, z)| Piece { kind: "camp_lantern".into(), x: x as f32, z: z as f32, yaw: 0., scale: 1., born: 0 })
        .find(|p| p.distance(at.x, at.z) >= 2.0 && world.preview_piece(p, None) == Ok(0))
        .expect("clear lamp site");
    let lamp_idx = STRUCTURES.iter().position(|&k| k == "camp_lantern").unwrap();
    let count_before = world.village_snapshot().pieces.len();
    let latest_before = world.village_snapshot().latest();
    {
        let mut t = app.world_mut().resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Build));
        t.act(Action::Tool(Tool::Build(lamp_idx)));
        t.queued = Some((Vec3::new(lamp_site.x, 0., lamp_site.z), false));
    }
    step_app(&mut app, 0.1);
    step_app(&mut app, 0.1);
    assert!(app.world().resource::<Tray>().queued.is_some());
    assert!((app.world().resource::<Tray>().elapsed - 0.2).abs() < 1e-5);
    let before_gap_drain = world.village_snapshot();
    drain_into(&mut app, &mut world);
    let after_gap_drain = world.village_snapshot();
    let lamp_id = after_gap_drain.latest();
    assert_eq!(lamp_id, latest_before + 1);
    assert_eq!(after_gap_drain.pieces[&lamp_id].kind, "camp_lantern");
    assert_eq!(after_gap_drain.pieces.len(), count_before + 1);
    assert!(app.world().resource::<Tray>().queued.is_none() && app.world().resource::<Tray>().elapsed == 0.);
    assert!((after_gap_drain.progress(oak) - before_gap_drain.progress(oak) - 0.2 / 80.).abs() < 1e-5);
    step_world(&mut app, &mut world, 0.1);
    assert_eq!(world.village_snapshot().latest(), lamp_id, "queued placement replayed");
    assert_eq!(world.village_snapshot().pieces.len(), count_before + 1, "queued placement replayed");

    // Closing Shaper during a worker gap discards accumulated elapsed before the runtime returns.
    step_app(&mut app, 0.2);
    assert!((app.world().resource::<Tray>().elapsed - 0.2).abs() < 1e-5);
    let before_close_gap = world.village_snapshot();
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    step_app(&mut app, 0.2);
    reset_inputs(&mut app);
    assert_eq!(app.world().resource::<Tray>().elapsed, 0.);
    drain_into(&mut app, &mut world);
    assert_eq!(*world.village_snapshot(), *before_close_gap);

    // 8s acorn Landing handoff stays alive across right-click release close while paused world stays frozen.
    {
        let mut world = island_world();
        let _ = place_arch(&mut world);
        let (mut tray, _, _) = plant_clear(&mut world, "hearth_oak");
        assert_eq!(advance_grow(&mut tray, &mut world, 1.6), "Acorn dropped / Release");
        let drop = tray.landing().unwrap();
        let mut app = clock_app(tray, true);
        set_cursor(&mut app, Some(Vec2::new(640., 360.)));
        step_world(&mut app, &mut world, 0.);
        {
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.press(MouseButton::Right);
            mouse.release(MouseButton::Right);
        }
        step_world(&mut app, &mut world, 0.5);
        reset_inputs(&mut app);
        let frozen = world.village_snapshot();
        assert!(!app.world().resource::<Tray>().active() && app.world().resource::<Tray>().landing() == Some(drop));
        step_world(&mut app, &mut world, 7.0);
        assert!(app.world().resource::<Tray>().landing() == Some(drop));
        assert_eq!(*world.village_snapshot(), *frozen);
        step_world(&mut app, &mut world, 1.0);
        assert!(app.world().resource::<Tray>().landing().is_none());
        assert_eq!(*world.village_snapshot(), *frozen);
    }
}

#[test]
fn menus_focus_loss_stations_world_change_opening_and_overlays_prevent_catch_up() {
    // 1. Private-constructor gates (`Opening`, `Station`, `Failed`) verified directly via ClockPolicy.
    let open = ClockPolicy {
        focused: true,
        island_v2: true,
        opening: false,
        loading: false,
        menu_blocked: false,
        station_open: false,
        conversation_blocked: false,
        held_object: false,
        paused: false,
        failed: false,
        tray_open: true,
    };
    for blocked in [
        ClockPolicy { opening: true, ..open },
        ClockPolicy { opening: true, paused: true, ..open },
        ClockPolicy { station_open: true, ..open },
        ClockPolicy { failed: true, ..open },
    ] {
        assert!(!blocked.allows_advance(), "{blocked:?}");
    }

    // 2. Real ECS schedule checks across menu, quit, focus (+ same-frame WindowFocused), station, speech, load, terrain, held, help.
    let mut world = island_world();
    let (mut tray, oak, _) = plant_clear(&mut world, "hearth_oak");
    tray.reset();
    tray.open = false;
    let mut app = clock_app(tray, false);
    app.init_resource::<god_hand::HandInteraction>()
        .init_resource::<ProductionConversationLineageUiState>()
        .init_resource::<ProductionRuntimeLoadRequest>();

    step_world(&mut app, &mut world, 0.);
    step_world(&mut app, &mut world, 0.2);
    let mut expected = world.village_snapshot();
    assert!(expected.progress(oak) > 0.);

    // Menu open -> zero advancement and zero catch-up when menu closes.
    app.world_mut().resource_mut::<menu::MenuState>().open_for_settings_test();
    step_world(&mut app, &mut world, 15.0);
    assert_eq!(*world.village_snapshot(), *expected);
    app.world_mut().insert_resource(menu::MenuState::default());
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 10.0, "menu close");

    // Quit capture blocks on frame 0 before menu::handle_input opens QuitSaving.
    app.world_mut().resource_mut::<menu::MenuState>().pending = Some(menu::Action::Quit);
    step_world(&mut app, &mut world, 0.2);
    assert_eq!(*world.village_snapshot(), *expected);
    app.world_mut().resource_mut::<menu::MenuState>().pending = None;
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 5.0, "quit cancel");

    // Window::focused = false -> zero advancement and zero catch-up on regain.
    set_window_focused(&mut app, false);
    step_world(&mut app, &mut world, 5.0);
    assert_eq!(*world.village_snapshot(), *expected);
    set_window_focused(&mut app, true);
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 4.0, "regain focus");

    // WindowFocused(false) before Window::focused flips blocks both input (F9) and clock on that exact frame.
    let win_entity = {
        let w = app.world_mut();
        w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap()
    };
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F9);
    app.world_mut().write_message(bevy::window::WindowEvent::WindowFocused(bevy::window::WindowFocused {
        window: win_entity,
        focused: false,
    }));
    step_world(&mut app, &mut world, 0.2);
    reset_inputs(&mut app);
    assert!(!app.world().resource::<Tray>().active(), "WindowFocused(false) slipped F9 input");
    assert_eq!(*world.village_snapshot(), *expected);
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 3.0, "WindowFocused blip");

    // Station interruption (single `interrupt` system run under `station_open`) prevents catch-up on exit.
    {
        use bevy::ecs::system::RunSystemOnce;
        app.world_mut().run_system_once(interrupt).unwrap();
    }
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 30.0, "station exit");

    // Speech composer blocks shortcuts and prevents catch-up on close.
    app.world_mut().resource_mut::<ProductionConversationLineageUiState>().open_player_speech_input();
    step_world(&mut app, &mut world, 5.0);
    assert_eq!(*world.village_snapshot(), *expected);
    app.world_mut().insert_resource(ProductionConversationLineageUiState::default());
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 5.0, "speech close");

    // Pending world load and non-v2 terrain drop latent time with zero catch-up.
    app.world_mut().resource_mut::<ProductionRuntimeLoadRequest>().pending = true;
    step_world(&mut app, &mut world, 4.0);
    assert_eq!(*world.village_snapshot(), *expected);
    app.world_mut().resource_mut::<ProductionRuntimeLoadRequest>().pending = false;
    step_world(&mut app, &mut world, 4.0);
    assert_eq!(*world.village_snapshot(), *expected);

    app.world_mut().insert_resource(creature_grounding::SelectedTerrain(alife_world::island_terrain()));
    step_world(&mut app, &mut world, 4.0);
    assert_eq!(*world.village_snapshot(), *expected);
    app.world_mut().insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 4.0, "terrain switch");

    // Held object: unpaused world advances passively, while paused (even with tray.open) freezes without catch-up.
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(99));
    step_world(&mut app, &mut world, 0.2);
    assert!((world.village_snapshot().progress(oak) - expected.progress(oak) - 0.2 / 80.).abs() < 1e-5);
    expected = world.village_snapshot();

    app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().pause();
    app.world_mut().resource_mut::<Tray>().open = true;
    step_world(&mut app, &mut world, 2.0);
    assert_eq!(*world.village_snapshot(), *expected, "held object while paused must not advance");
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = None;
    expected = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 5.0, "release held object");

    // Help overlay while paused outside Shaper stays frozen; opening Shaper hides Help and resumes without catch-up.
    app.world_mut().resource_mut::<Tray>().open = false;
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
    step_world(&mut app, &mut world, 2.0);
    assert_eq!(*world.village_snapshot(), *expected);
    app.world_mut().resource_mut::<Tray>().open = true;
    let _ = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &expected, 5.0, "open Shaper over help");
}

#[test]
fn schedule_pause_is_authoritative_over_stale_ux_flag_and_ux_fallback_works() {
    let mut world = island_world();
    let (mut tray, oak, _) = plant_clear(&mut world, "hearth_oak");
    tray.reset();
    tray.open = false;
    let mut app = clock_app(tray, true);

    // Schedule paused while UX flag is stale false -> schedule wins (frozen).
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
    step_world(&mut app, &mut world, 0.);
    let frozen = world.village_snapshot();
    step_world(&mut app, &mut world, 0.2);
    assert_eq!(*world.village_snapshot(), *frozen);

    // Schedule running while UX flag is stale true -> schedule wins.
    app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().toggle_playback();
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    let progressed = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &frozen, 0.2, "schedule unpause");

    // Without a schedule resource, UX paused flag gates closed vs open Shaper.
    app.world_mut().remove_resource::<ProductionGpuBrainTickScheduleResource>();
    step_world(&mut app, &mut world, 0.2);
    assert_eq!(*world.village_snapshot(), *progressed);
    app.world_mut().resource_mut::<Tray>().open = true;
    let _ = assert_reanchors_without_catch_up(&mut app, &mut world, oak, &progressed, 0.2, "ux fallback open");
}
