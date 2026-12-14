//! Native CPU tests of the production modal/input transitions, without a GPU.
use super::*;
use bevy::ecs::message::Messages;
use bevy::input::keyboard::Key;
use serde_json::json;

fn keys(codes: &[KeyCode]) -> ButtonInput<KeyCode> {
    let mut keys = ButtonInput::default();
    for &code in codes {
        keys.press(code);
    }
    keys
}
fn key_frame(state: &mut MenuState, codes: &[KeyCode]) -> InputOutcome {
    state.input(
        &keys(codes),
        false,
        false,
        codes
            .iter()
            .any(|code| matches!(code, KeyCode::Enter | KeyCode::NumpadEnter)),
        None,
        false,
        &[],
        false,
        false,
        LoadAvailability::Ready,
    )
}
fn release(state: &mut MenuState) {
    key_frame(state, &[]);
}

#[test]
fn failed_quit_needs_a_new_decision_and_defaults_to_staying() {
    let mut state = MenuState::default();
    state.open(true);
    state.quit_failed("test failure");
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    assert_eq!(state.screen, Screen::QuitFailed);
    release(&mut state);
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    assert_eq!(state.screen, Screen::Main);

    state.quit_failed("test failure");
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowDown]);
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    assert_eq!(state.pending, Some(Action::Quit));

    state.quit_failed("test failure");
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowUp]);
    assert!(key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
}

#[test]
fn failed_quit_rejects_held_pointer_and_stale_clicks() {
    let mut state = MenuState::default();
    state.quit_failed("test failure");
    let mut frame = |down, pressed, hit| {
        state
            .input(
                &keys(&[]),
                down,
                pressed,
                false,
                None,
                hit,
                &[(Screen::QuitFailed, Action::DiscardAndQuit)],
                true,
                false,
                LoadAvailability::Unavailable,
            )
            .discard_and_quit
    };
    assert!(!frame(true, true, true));
    assert!(!frame(false, false, false));
    assert!(!frame(true, true, true));
    assert!(!frame(false, false, true));
    assert!(!frame(true, false, true));
    assert!(frame(true, true, true));
}

fn prompt(origin: Screen, paused: bool) -> MenuState {
    let mut state = MenuState::default();
    if origin != Screen::Closed {
        state.open(paused);
        state.screen = origin;
    }
    assert!(state.request_load(paused, LoadAvailability::Ready));
    state
}

#[test]
fn closed_l_and_menu_load_open_same_cancel_default_without_queueing() {
    let mut state = MenuState::default();
    let outcome = key_frame(&mut state, &[KeyCode::KeyL, KeyCode::Enter]);
    assert!(outcome.opening);
    assert_eq!(state.screen, Screen::ConfirmLoad);
    assert_eq!(state.selected, 0);
    assert_eq!(state.pending, None);
    assert!(state.captured && state.release_gate);
    let mut state = MenuState::default();
    state.open(false);
    state.input(
        &keys(&[]),
        true,
        true,
        false,
        None,
        false,
        &[
            (Screen::Main, Action::Load),
            (Screen::ConfirmLoad, Action::ConfirmLoad),
        ],
        false,
        false,
        LoadAvailability::Ready,
    );
    assert_eq!(state.screen, Screen::ConfirmLoad);
    assert_eq!(state.pending, None);
}

#[test]
fn cancel_returns_to_invoking_page_and_restores_only_owned_pause() {
    for origin in [
        Screen::Closed,
        Screen::Main,
        Screen::Speed,
        Screen::Settings,
    ] {
        for paused in [false, true] {
            let mut state = prompt(origin, paused);
            let outcome = key_frame(&mut state, &[KeyCode::Escape]);
            assert_eq!(state.screen, origin);
            assert_eq!(
                outcome.resume,
                (origin == Screen::Closed).then_some(!paused)
            );
            assert!(state.captured && state.release_gate);
            assert_eq!(state.pending, None);
            assert_eq!(state.load_phase, LoadPhase::Idle);
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn acceptance_and_application_require_fresh_ready_consent_and_are_one_shot() {
    let mut state = prompt(Screen::Closed, false);
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready)); // Opening gate.
    release(&mut state);
    assert!(!state.queue_confirmed_load(LoadAvailability::Busy));
    assert_eq!(state.load_phase, LoadPhase::Confirming);
    assert_eq!(state.selected, 0);
    assert!(state.release_gate);
    assert!(!state.begin_load_application(true)); // Becoming idle never queues.
    release(&mut state);
    assert!(state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(state.begin_load_application(true));
    assert!(!state.begin_load_application(true));
    assert!(state.busy());
    state.finish_load();
    assert_eq!(state.screen, Screen::Main);
    assert_eq!(state.load_phase, LoadPhase::Idle);
    assert!(state.captured && state.release_gate);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn stale_or_newly_busy_queued_request_is_consumed_without_replacing_world() {
    for consent in [false, true] {
        let mut world = World::new();
        let old = world.spawn(Name::new("current unsaved world")).id();
        let mut state = prompt(Screen::Closed, false);
        release(&mut state);
        if consent {
            assert!(state.queue_confirmed_load(LoadAvailability::Ready));
        }
        world.insert_resource(state);
        let mut request = ProductionRuntimeLoadRequest::default();
        assert!(request.queue());
        world.insert_resource(request);
        apply_production_runtime_load(&mut world); // No runtime: application recheck fails.
        assert!(world.get::<Name>(old).is_some());
        assert!(!world.resource_mut::<ProductionRuntimeLoadRequest>().take());
        assert_ne!(
            world.resource::<MenuState>().load_phase,
            LoadPhase::Applying
        );
    }
}

#[derive(Resource, Default)]
struct ReaderRuns(usize);
fn ready_input(world: &mut World) {
    handle_input_with_availability(world, LoadAvailability::Ready);
}
fn input_app() -> App {
    let mut app = App::new();
    app.insert_resource(ux())
        .init_resource::<MenuState>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<Messages<KeyboardInput>>()
        .init_resource::<Messages<bevy::input::mouse::MouseWheel>>()
        .init_resource::<ReaderRuns>();
    #[cfg(feature = "gpu-runtime")]
    app.insert_resource(
        LiveBrainPresentationFrameResource::from_authoritative_world(
            &alife_world::HeadlessScenarioBuilder::new(21)
                .build()
                .unwrap(),
        )
        .unwrap(),
    );
    spawn_ui(app.world_mut());
    app.add_systems(
        Update,
        (
            ready_input,
            (|mut runs: ResMut<ReaderRuns>| runs.0 += 1).run_if(world_input_allowed),
        )
            .chain(),
    );
    app
}
fn frame(app: &mut App, codes: &[KeyCode], repeat: bool) {
    *app.world_mut().resource_mut::<ButtonInput<KeyCode>>() = keys(codes);
    let mut messages = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
    messages.clear();
    for &code in codes {
        messages.write(KeyboardInput {
            key_code: code,
            logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
            state: ButtonState::Pressed,
            text: None,
            repeat,
            window: Entity::PLACEHOLDER,
        });
    }
    app.update();
}

#[test]
fn actual_input_blocks_opening_and_dismissal_frames_and_requires_raw_fresh_enter() {
    let mut app = input_app();
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .pending_food_move = Some(WorldEntityId(9));
    frame(&mut app, &[KeyCode::KeyL, KeyCode::Enter], false);
    assert_eq!(
        app.world().resource::<MenuState>().screen,
        Screen::ConfirmLoad
    );
    assert!(
        app.world()
            .resource::<Fvr05ProductionUxStateResource>()
            .settings
            .paused
    );
    assert!(app
        .world()
        .resource::<Fvr05ProductionUxStateResource>()
        .pending_food_move
        .is_none());
    frame(&mut app, &[KeyCode::Enter], true);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::ArrowDown], false);
    frame(&mut app, &[KeyCode::Enter], true);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[KeyCode::Enter], false);
    assert_eq!(
        app.world().resource::<MenuState>().pending,
        Some(Action::ConfirmLoad)
    );
    frame(&mut app, &[KeyCode::Escape, KeyCode::Enter], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);
    frame(&mut app, &[], false); // Normal world input resumes after complete release.
    assert_eq!(app.world().resource::<ReaderRuns>().0, 2);
}

// UI-only resource metadata; this does not construct or select a GPU runtime.
pub(super) fn ux() -> Fvr05ProductionUxStateResource {
    let profile = ProductionFrontendProfileId::MinimumSettings30x30;
    Fvr05ProductionUxStateResource{
        settings:Fvr05ProductionUxSettings{
            schema:"alife.fvr05.production_ux.v1".into(),schema_version:1,
            selected_profile:profile,preferred_profile_for_next_launch:profile,
            active_inspector_tab:Fvr05ProductionInspectorTab::Creature,enabled_overlays:vec![],
            camera_mode:"orbit".into(),paused:false,run_mode:None,simulation_speed:1.0,
            follow_selection:false,show_menu:false,show_settings:false,show_overlays:false,
            pause_on_focus_loss:true,
            preferences: Default::default(),selected_stable_id:None,source_save_path:String::new(),
            runtime_save_path:String::new(),created_world_save_path:String::new(),
            asset_manifest_path:String::new(),backend_descriptor:"UI-only fixture".into(),
            validation_receipt:String::new()},
        animation_speed:0.0,debug_mode:false,show_help:false,ui_settings_path:PathBuf::new(),
        source_save_path:PathBuf::new(),asset_root:PathBuf::new(),profile_id:profile,
        profile_budget:profile.budget(),population:0,resolution:(1280,720),
        save_metadata:ProductionSaveMetadata{
            save_id:"UI-only fixture".into(),deterministic_seed:21,selected_profile:profile.label().into(),
            profile_budget_version:1,save_schema:String::new(),save_schema_version:1,
            config_schema:String::new(),config_schema_version:1,object_count:0,creature_count:0,
            asset_count:0,voxel_backend_schema:None,voxel_visible_chunk_signatures:0,
            voxel_materialized_chunks:0,voxel_resource_hazard_refs:0,voxel_stable_selection_refs:0,
            voxel_dirty_region_count:0,gpu_runtime_schema:None,
            gpu_runtime_selected_backend:"Unavailable".into(),
            gpu_runtime_unavailable_reason:Some("CPU UI fixture".into()),
            gpu_runtime_no_active_bulk_readback:true,gpu_runtime_compact_action_readback_bytes:0,
            gpu_runtime_checkpoint_label:String::new()},
        selected_backend:"Unavailable".into(),adapter_name:String::new(),backend_api:String::new(),
        graphics_backend:String::new(),unavailable_reason:"CPU UI fixture".into(),
        renderer_profile:String::new(),state_trace:String::new(),
        gpu_runtime_state:serde_json::from_value(json!({
            "schema":"UI-only fixture","schema_version":1,"requested_backend_mode":"GpuAuthoritative",
            "selected_backend_mode":"Unavailable","adapter_identity":{"adapter_name":null,
                "backend_api":null,"adapter_type":null,"driver":null,"driver_info":null},
            "validation_profile":"UI-only fixture","brain_residency_slots":{"hot_slots":0,
                "warm_slots":0,"cold_slots":0},"class_bucket_allocations":[],
            "active_profile_caps":{"target_fps":0,"target_frame_ms":0.0,"renderer_reserve_ms":0.0,
                "gpu_neural_budget_ms":0.0,"neural_heap_mb":0,"staging_readback_budget_kib":0,
                "chunk_activation_radius":0,"active_chunk_cap":0,"vfx_budget":"none",
                "adaptive_throttling_order":[]},
            "shader_abi_versions":{"shader_manifest":[],"abi_manifest":[]},
            "authority":{"authoritative":false,"failure_stops_learned_actions":true,"finite_rejections":0},
            "last_safe_checkpoint":{"save_id":"UI-only fixture","world_tick":0,
                "sealed_patch_boundary":true,"checkpoint_label":"UI-only fixture"},
            "unavailable_reason":"CPU UI fixture","selected_scale_profile":"UI-only fixture",
            "compact_action_readback_bytes_per_creature":0,"no_active_bulk_readback":true})).unwrap(),
        last_action:String::new(),last_error:None,pending_food_move:None,
        #[cfg(feature="gpu-runtime")] last_manual_checkpoint_status:None,
    }
}

pub(super) mod accessible_input {
    use super::*;

    use bevy::a11y::ActionRequest;

    fn app() -> App {
        let mut app = input_app();
        app.add_plugins(bevy::app::TaskPoolPlugin::default())
            .init_resource::<sanctuary::Shelf>();
        app.init_resource::<Messages<ActionRequest>>().add_systems(
            Update,
            (
                status_hud::collect_input.before(ready_input),
                (sync_ui, adapt_layout).chain().after(ready_input),
            ),
        );
        status_hud::spawn(app.world_mut());
        if let Some(entry) = app
            .world_mut()
            .query::<(Entity, &Control)>()
            .iter(app.world())
            .find_map(|(entity, action)| (*action == Control::Menu).then_some(entity))
        {
            app.world_mut()
                .entity_mut(entry)
                .insert(InheritedVisibility::VISIBLE);
        }
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        frame(&mut app, &[], false);
        app
    }
    fn button(world: &mut World, screen: Screen, action: Action) -> Entity {
        if screen == Screen::Closed && action == Action::Open {
            return world
                .query::<(Entity, &Control)>()
                .iter(world)
                .find_map(|(entity, action)| (*action == Control::Menu).then_some(entity))
                .unwrap();
        }
        world
            .query::<(Entity, &MenuButton)>()
            .iter(world)
            .find_map(|(entity, button)| {
                (button.screen == screen && button.action == action).then_some(entity)
            })
            .unwrap()
    }
    fn install_cpu_ui(app: &mut App) {
        app.add_plugins((
            bevy::asset::AssetPlugin::default(),
            bevy::text::TextPlugin,
            bevy::ui::UiPlugin,
        ))
        .init_resource::<Assets<bevy::image::TextureAtlasLayout>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<bevy::input::touch::Touches>()
        .init_resource::<bevy::picking::hover::HoverMap>()
        .init_resource::<bevy::picking::events::PointerState>()
        .init_resource::<Messages<bevy::picking::pointer::PointerInput>>()
        .init_resource::<Messages<bevy::picking::backend::PointerHits>>();
    }

    pub(in super::super) fn cpu_ui_app() -> App {
        let mut app = app();
        install_cpu_ui(&mut app);
        app.world_mut().spawn((
            Camera2d,
            Camera {
                computed: bevy::camera::ComputedCameraValues {
                    target_info: Some(bevy::camera::RenderTargetInfo {
                        physical_size: UVec2::new(1280, 720),
                        scale_factor: 1.0,
                    }),
                    ..default()
                },
                viewport: Some(bevy::camera::Viewport {
                    physical_size: UVec2::new(1280, 720),
                    ..default()
                }),
                ..default()
            },
            bevy::camera::RenderTarget::default(),
        ));
        // Renderer-free fixture: supply ancestor visibility and hierarchy stack;
        // geometry, cursor conversion and Interaction use actual Bevy systems.
        fn stack(world: &mut World) {
            fn walk(world: &World, entity: Entity, shown: bool, nodes: &mut Vec<(Entity, bool)>) {
                let shown = shown
                    && world
                        .get::<Node>(entity)
                        .is_none_or(|node| node.display != Display::None);
                nodes.push((entity, shown));
                if let Some(children) = world.get::<Children>(entity) {
                    for child in children.iter() {
                        walk(world, child, shown, nodes);
                    }
                }
            }
            let roots = world
                .query_filtered::<Entity, Or<(With<MenuRoot>, With<Control>)>>()
                .iter(world)
                .collect::<Vec<_>>();
            let mut nodes = vec![];
            for root in roots {
                walk(world, root, true, &mut nodes);
            }
            for &(entity, shown) in &nodes {
                world.entity_mut(entity).insert(if shown {
                    bevy::camera::visibility::InheritedVisibility::VISIBLE
                } else {
                    bevy::camera::visibility::InheritedVisibility::HIDDEN
                });
            }
            world.insert_resource(bevy::ui::UiStack {
                partition: std::iter::once(0..nodes.len()).collect(),
                uinodes: nodes.into_iter().map(|(entity, _)| entity).collect(),
            });
        }
        app.add_systems(
            Update,
            (stack, bevy::ui::ui_focus_system)
                .chain()
                .before(ready_input),
        );
        frame(&mut app, &[], false);
        frame(&mut app, &[], false);
        app
    }

    #[test]
    fn actual_ui_focus_keeps_pointer_menu_open_and_save_functional() {
        let mut app = cpu_ui_app();
        for (screen, action) in [(Screen::Closed, Action::Open), (Screen::Main, Action::Save)] {
            let entity = button(app.world_mut(), screen, action);
            let point = app
                .world()
                .get::<bevy::ui::UiGlobalTransform>(entity)
                .unwrap()
                .translation;
            assert!(app.world().get::<ComputedNode>(entity).unwrap().size.x > 0.0);
            app.world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(app.world_mut())
                .unwrap()
                .set_cursor_position(Some(point));
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .reset_all();
            frame(&mut app, &[], false);
            assert_eq!(
                app.world().get::<Interaction>(entity),
                Some(&Interaction::Hovered)
            );
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            frame(&mut app, &[], false);
            assert_eq!(
                app.world().get::<Interaction>(entity),
                Some(&Interaction::Pressed)
            );
            assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
            if action == Action::Save {
                assert_eq!(
                    app.world_mut().resource_mut::<MenuState>().pending.take(),
                    Some(Action::Save)
                );
                frame(&mut app, &[], false);
                assert_eq!(app.world().resource::<MenuState>().pending, None);
            }
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            frame(&mut app, &[], false);
        }
    }

    #[test]
    fn f5_exposes_without_modal_lock_and_confirm_arms_without_wiggle() {
        let mut state = MenuState::default();
        let outcome = key_frame(&mut state, &[KeyCode::F5]);
        assert!(!outcome.opening);
        assert_eq!(state.screen, Screen::Closed);
        assert_eq!(state.plate_action, Some(Action::Expose));
        assert!(!state.captured);

        // ConfirmLoad arms pointer confirmation while cursor rests stationary on Confirm button.
        let mut load_state = prompt(Screen::Closed, false);
        release(&mut load_state);
        load_state.input(
            &keys(&[]),
            false,
            false,
            false,
            Some(Vec2::new(100.0, 100.0)),
            true,
            &[],
            false,
            false,
            LoadAvailability::Ready,
        );
        assert!(load_state.pointer_confirm_armed);

        let shelf = sanctuary::Shelf::default();
        assert!(!shelf.available(Action::Continue));

        let mut app = app();
        app.world_mut().resource_mut::<MenuState>().open(false);
        app.world_mut().resource_mut::<MenuState>().release_gate = false;
        let load_btn = button(app.world_mut(), Screen::Main, Action::Load);
        let expected_index = MAIN.iter().position(|(a, _)| *a == Action::Load).unwrap();
        app.world_mut()
            .resource_mut::<Messages<ActionRequest>>()
            .write(ActionRequest(accesskit::ActionRequest {
                action: accesskit::Action::Focus,
                target: accesskit::NodeId(load_btn.to_bits()),
                data: None,
            }));
        frame(&mut app, &[], false);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        assert_eq!(app.world().resource::<MenuState>().selected, expected_index);
    }
}
