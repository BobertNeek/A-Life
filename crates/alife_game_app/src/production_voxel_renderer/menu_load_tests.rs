//! Native CPU tests of production menu modal/input/load/quit transitions.
use super::*;
use bevy::ecs::message::Messages;
use bevy::input::keyboard::Key;
use serde_json::json;

fn keys(codes: &[KeyCode]) -> ButtonInput<KeyCode> {
    let mut k = ButtonInput::default();
    for &c in codes {
        k.press(c);
    }
    k
}
fn key_frame(state: &mut MenuState, codes: &[KeyCode]) -> InputOutcome {
    let enter = codes.iter().any(|c| matches!(c, KeyCode::Enter | KeyCode::NumpadEnter));
    state.input(&keys(codes), false, false, enter, None, false, &[], false, false, LoadAvailability::Ready)
}
fn release(state: &mut MenuState) {
    key_frame(state, &[]);
}
fn prompt(origin: Screen, paused: bool) -> MenuState {
    let mut s = MenuState::default();
    if origin != Screen::Closed {
        s.open(paused);
        s.screen = origin;
    }
    assert!(s.request_load(paused, LoadAvailability::Ready));
    s
}

#[derive(Resource, Default)]
struct ReaderRuns(usize);
fn ready_input(world: &mut World) {
    handle_input_with_availability(world, LoadAvailability::Ready);
}

pub(super) fn ux() -> Fvr05ProductionUxStateResource {
    let profile = ProductionFrontendProfileId::MinimumSettings30x30;
    Fvr05ProductionUxStateResource {
        settings: Fvr05ProductionUxSettings {
            schema: "alife.fvr05.production_ux.v1".into(), schema_version: 1, selected_profile: profile,
            preferred_profile_for_next_launch: profile, active_inspector_tab: Fvr05ProductionInspectorTab::Creature,
            enabled_overlays: vec![], camera_mode: "orbit".into(), paused: false, run_mode: None, simulation_speed: 1.0,
            follow_selection: false, show_menu: false, show_settings: false, show_overlays: false, pause_on_focus_loss: true,
            preferences: Default::default(), selected_stable_id: None, source_save_path: String::new(),
            runtime_save_path: String::new(), created_world_save_path: String::new(), asset_manifest_path: String::new(),
            backend_descriptor: "UI-only fixture".into(), validation_receipt: String::new(),
        },
        animation_speed: 0.0, debug_mode: false, show_help: false, ui_settings_path: PathBuf::new(),
        source_save_path: PathBuf::new(), asset_root: PathBuf::new(), profile_id: profile, profile_budget: profile.budget(),
        population: 0, resolution: (1280, 720),
        save_metadata: ProductionSaveMetadata {
            save_id: "UI-only fixture".into(), deterministic_seed: 21, selected_profile: profile.label().into(),
            profile_budget_version: 1, save_schema: String::new(), save_schema_version: 1, config_schema: String::new(),
            config_schema_version: 1, object_count: 0, creature_count: 0, asset_count: 0, voxel_backend_schema: None,
            voxel_visible_chunk_signatures: 0, voxel_materialized_chunks: 0, voxel_resource_hazard_refs: 0,
            voxel_stable_selection_refs: 0, voxel_dirty_region_count: 0, gpu_runtime_schema: None,
            gpu_runtime_selected_backend: "Unavailable".into(), gpu_runtime_unavailable_reason: Some("CPU UI fixture".into()),
            gpu_runtime_no_active_bulk_readback: true, gpu_runtime_compact_action_readback_bytes: 0, gpu_runtime_checkpoint_label: String::new(),
        },
        selected_backend: "Unavailable".into(), adapter_name: String::new(), backend_api: String::new(),
        graphics_backend: String::new(), unavailable_reason: "CPU UI fixture".into(), renderer_profile: String::new(),
        state_trace: String::new(),
        gpu_runtime_state: serde_json::from_value(json!({
            "schema":"UI-only fixture","schema_version":1,"requested_backend_mode":"GpuAuthoritative",
            "selected_backend_mode":"Unavailable","adapter_identity":{"adapter_name":null,"backend_api":null,"adapter_type":null,"driver":null,"driver_info":null},
            "validation_profile":"UI-only fixture","brain_residency_slots":{"hot_slots":0,"warm_slots":0,"cold_slots":0},"class_bucket_allocations":[],
            "active_profile_caps":{"target_fps":0,"target_frame_ms":0.0,"renderer_reserve_ms":0.0,"gpu_neural_budget_ms":0.0,"neural_heap_mb":0,"staging_readback_budget_kib":0,"chunk_activation_radius":0,"active_chunk_cap":0,"vfx_budget":"none","adaptive_throttling_order":[]},
            "shader_abi_versions":{"shader_manifest":[],"abi_manifest":[]},"authority":{"authoritative":false,"failure_stops_learned_actions":true,"finite_rejections":0},
            "last_safe_checkpoint":{"save_id":"UI-only fixture","world_tick":0,"sealed_patch_boundary":true,"checkpoint_label":"UI-only fixture"},
            "unavailable_reason":"CPU UI fixture","selected_scale_profile":"UI-only fixture","compact_action_readback_bytes_per_creature":0,"no_active_bulk_readback":true
        })).unwrap(),
        last_action: String::new(), last_error: None, pending_food_move: None,
        #[cfg(feature = "gpu-runtime")] last_manual_checkpoint_status: None,
    }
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
            &alife_world::HeadlessScenarioBuilder::new(21).build().unwrap(),
        )
        .unwrap(),
    );
    spawn_ui(app.world_mut());
    app.add_systems(Update, (ready_input, (|mut r: ResMut<ReaderRuns>| r.0 += 1).run_if(world_input_allowed)).chain());
    app
}

fn frame(app: &mut App, codes: &[KeyCode], repeat: bool) {
    let window = app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .iter(app.world())
        .next()
        .unwrap_or(Entity::PLACEHOLDER);
    *app.world_mut().resource_mut::<ButtonInput<KeyCode>>() = keys(codes);
    let mut msgs = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
    msgs.clear();
    for &key_code in codes {
        msgs.write(KeyboardInput {
            key_code,
            logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
            state: ButtonState::Pressed,
            text: None,
            repeat,
            window,
        });
    }
    app.update();
}

#[test]
fn destructive_prompts_default_to_cancel_and_require_fresh_consent() {
    // QuitFailed defaults to staying, requires arrow up + fresh Enter to discard
    let mut state = MenuState::default();
    state.open(true);
    state.quit_failed("test failure");
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowUp]);
    assert!(key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);

    // ConfirmLoad rejects held pointer and Escape cancels back to origin with owned pause
    for origin in [Screen::Closed, Screen::Main, Screen::Speed] {
        let mut s = prompt(origin, false);
        let out = key_frame(&mut s, &[KeyCode::Escape]);
        assert_eq!(s.screen, origin);
        assert_eq!(out.resume, (origin == Screen::Closed).then_some(true));
        assert_eq!(s.load_phase, LoadPhase::Idle);
    }

    // Same-frame navigation + Enter never triggers destructive action
    let mut s = prompt(Screen::Closed, false);
    release(&mut s);
    let _ = key_frame(&mut s, &[KeyCode::ArrowDown, KeyCode::Enter]);
    assert_eq!(s.pending, None);
    assert_eq!(s.rows()[s.selected].0, Action::ConfirmLoad);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn load_queue_and_application_are_one_shot_and_fail_closed_when_unavailable() {
    let mut state = prompt(Screen::Closed, false);
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready)); // release gate
    release(&mut state);
    assert!(!state.queue_confirmed_load(LoadAvailability::Busy));
    release(&mut state);
    assert!(state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(state.begin_load_application(true));
    assert!(state.busy());
    state.finish_load();
    assert_eq!(state.screen, Screen::Main);
    assert_eq!(state.load_phase, LoadPhase::Idle);

    // No runtime: queued request is consumed without mutating world
    let mut world = World::new();
    let old = world.spawn(Name::new("unsaved world")).id();
    let mut s = prompt(Screen::Closed, false);
    release(&mut s);
    assert!(s.queue_confirmed_load(LoadAvailability::Ready));
    world.insert_resource(s);
    let mut req = ProductionRuntimeLoadRequest::default();
    assert!(req.queue());
    world.insert_resource(req);
    apply_production_runtime_load(&mut world);
    assert!(world.get::<Name>(old).is_some());
    assert!(!world.resource_mut::<ProductionRuntimeLoadRequest>().take());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn between_ticks_shortcuts_fire_once_and_respect_window_focus() {
    use crate::bevy_shell::ProductionGpuBrainTickScheduleResource as Schedule;
    use crate::production_voxel_renderer::try_hud_input_between_ticks;
    use crate::ProductionRunMode::{FourX, OneX, TwoX};
    let mut app = input_app();
    let w = app.world_mut();
    w.init_resource::<HudInput>();
    w.insert_resource(Schedule::new(0));
    let window = w.spawn((Window::default(), PrimaryWindow)).id();
    *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Digit4]);
    assert!(try_hud_input_between_ticks(w));
    assert_eq!(w.resource::<Schedule>().run_mode(), FourX);

    w.get_mut::<Window>(window).unwrap().focused = false;
    *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Digit2]);
    assert!(!try_hud_input_between_ticks(w));
    assert_eq!(w.resource::<Schedule>().run_mode(), FourX);

    w.get_mut::<Window>(window).unwrap().focused = true;
    *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Digit2]);
    assert!(try_hud_input_between_ticks(w));
    assert_eq!(w.resource::<Schedule>().run_mode(), TwoX);
    let _ = OneX;
}

#[test]
fn input_blocks_unfocused_window_opening_and_repeat_enter() {
    let mut app = input_app();
    let window = app.world_mut().spawn((Window::default(), PrimaryWindow)).id();
    app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
    frame(&mut app, &[KeyCode::KeyL], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 0);

    app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);

    frame(&mut app, &[KeyCode::KeyL, KeyCode::Enter], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmLoad);
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::ArrowDown], false);
    frame(&mut app, &[KeyCode::Enter], true); // OS repeat ignored
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[KeyCode::Enter], false);
    assert_eq!(app.world().resource::<MenuState>().pending, Some(Action::ConfirmLoad));
    frame(&mut app, &[KeyCode::Escape], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 2);
}

#[test]
fn accessible_cancel_wins_over_confirm_and_f5_exposes_without_locking() {
    let mut state = MenuState::default();
    let out = key_frame(&mut state, &[KeyCode::F5]);
    assert!(
        !out.opening && state.screen == Screen::Closed && state.plate_action == Some(Action::Expose) && !state.captured
    );

    let mut app = input_app();
    app.init_resource::<Messages<ActionRequest>>();
    app.world_mut().spawn((Window::default(), PrimaryWindow));
    frame(&mut app, &[KeyCode::KeyL], false);
    frame(&mut app, &[], false);
    let find_btn = |w: &mut World, act: Action| {
        w.query::<(Entity, &MenuButton)>()
            .iter(w)
            .find_map(|(e, b)| (b.screen == Screen::ConfirmLoad && b.action == act).then_some(e.to_bits()))
            .unwrap()
    };
    let confirm = find_btn(app.world_mut(), Action::ConfirmLoad);
    let cancel = find_btn(app.world_mut(), Action::CancelLoad);
    for t in [confirm, u64::MAX, cancel] {
        app.world_mut().resource_mut::<Messages<ActionRequest>>().write(ActionRequest(accesskit::ActionRequest {
            action: accesskit::Action::Click,
            target: accesskit::NodeId(t),
            data: None,
        }));
    }
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
}
