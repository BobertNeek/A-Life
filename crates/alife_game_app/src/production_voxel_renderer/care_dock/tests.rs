//! Actual CPU UiSurface layout and frontend care dock contract tests.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord};
use bevy::app::{HierarchyPropagatePlugin, PostUpdate, PropagateSet};
use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
use bevy::ecs::message::Messages;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::ui::update::propagate_ui_target_cameras;
use bevy::ui::{ui_layout_system, ui_surface::UiSurface, ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiScale};
use serde_json::json;

#[cfg(feature = "production-voxel-frontend")]
mod playthrough;

pub(super) fn authoritative_world() -> HeadlessWorld {
    let organism = OrganismId(1);
    let mut world = HeadlessScenarioBuilder::new(21)
        .agent("agent", organism, Vec3f::ZERO)
        .agent("unregistered", OrganismId(2), Vec3f::new(6.0, 2.0, 0.0))
        .food("food", Vec3f::new(3.0, 1.0, 0.0), 0.5)
        .build()
        .unwrap();
    let entity = world.entity_id("agent").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        21,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let chemistry = alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(organism, entity, genome, phenotype, chemistry, Tick::ZERO).unwrap(),
        )
        .unwrap();
    world
}

fn reference(kind: StableVoxelRefKind, id: Option<WorldEntityId>) -> StableVoxelObjectRef {
    let tile = VoxelTileCoord::new(4, 7);
    StableVoxelObjectRef { kind, stable_id: id, chunk: VoxelChunkCoord::for_tile(16, tile), tile: Some(tile) }
}

pub(in crate::production_voxel_renderer) fn ux() -> Fvr05ProductionUxStateResource {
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
            speech_word_bindings_by_save: Default::default(),
        },
        animation_speed: 0.0, debug_mode: false, show_help: false, ui_settings_path: PathBuf::new(),
        source_save_path: PathBuf::new(), asset_root: PathBuf::new(), shared_asset_root: PathBuf::new(), profile_id: profile, profile_budget: profile.budget(),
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
        last_action: String::new(), last_error: None, profile_recovery_pending: false, menu_saved_pause: None, focus_suspended: false, pending_food_move: None,
        #[cfg(feature = "gpu-runtime")] last_manual_checkpoint_status: None,
        #[cfg(feature = "gpu-runtime")] manual_save_rejected: false,
    }
}

pub(crate) fn open_picker(w: &mut World, basket: Option<bool>) {
    let mut state = w.resource_mut::<State>();
    state.feed_open = basket == Some(true);
    state.drawer.open = basket == Some(false);
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn editor_controls(w: &mut World) -> [Entity; 3] {
    w.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    status_hud::spawn(w);
    status_hud::sync(w);
    let talk = w
        .query::<(Entity, &status_hud::Control)>()
        .iter(w)
        .find_map(|(e, c)| (*c == status_hud::Control::Talk).then_some(e))
        .unwrap();
    let name = w.query_filtered::<Entity, With<status_hud::RenameButton>>().single(w).unwrap();
    [talk, action_entity(w, Action::Speech), name]
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn picker_open(w: &World) -> bool {
    w.resource::<State>().picker_open()
}

pub(crate) fn layout_app(size: Vec2) -> App {
    let mut app = App::new();
    app.add_plugins((
        HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
        HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
    ));
    app.init_resource::<UiScale>()
        .init_resource::<UiSurface>()
        .init_resource::<bevy::text::TextPipeline>()
        .init_resource::<bevy::text::FontCx>()
        .init_resource::<bevy::text::RemSize>();
    app.add_systems(PostUpdate, (ApplyDeferred, propagate_ui_target_cameras, ui_layout_system).chain());
    app.configure_sets(
        PostUpdate,
        PropagateSet::<ComputedUiTargetCamera>::default().after(propagate_ui_target_cameras).before(ui_layout_system),
    );
    app.configure_sets(
        PostUpdate,
        PropagateSet::<ComputedUiRenderTargetInfo>::default()
            .after(propagate_ui_target_cameras)
            .before(ui_layout_system),
    );
    app.world_mut().spawn((
        Camera2d,
        Camera {
            computed: ComputedCameraValues {
                target_info: Some(RenderTargetInfo { physical_size: size.as_uvec2(), scale_factor: 1.0 }),
                ..default()
            },
            viewport: Some(Viewport { physical_size: size.as_uvec2(), ..default() }),
            ..default()
        },
    ));
    app.world_mut().spawn((Window { resolution: (size.x as u32, size.y as u32).into(), ..default() }, PrimaryWindow));
    app.insert_resource(ux()).insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: None, selected: None });
    spawn(app.world_mut());
    sync(app.world_mut());
    app
}

#[derive(Debug, PartialEq)]
enum Call {
    Food(Vec3f),
    Toy(OrganismId),
    Care(OrganismId, Vec3f, alife_world::PlayerInteractionV1),
}
struct TestPort {
    world: HeadlessWorld,
    calls: Vec<Call>,
    reject: bool,
}
impl TestPort {
    fn new() -> Self {
        Self { world: authoritative_world(), calls: vec![], reject: false }
    }
    fn res(&self) -> Result<WorldEntityId, GameAppShellError> {
        if self.reject {
            Err(GameAppShellError::InvalidProductionFrontend { message: "world declined fixture".into() })
        } else {
            Ok(WorldEntityId(41))
        }
    }
}
impl CarePort for TestPort {
    fn world(&self) -> &HeadlessWorld {
        &self.world
    }
    fn food(&mut self, p: Vec3f) -> Result<WorldEntityId, GameAppShellError> {
        self.calls.push(Call::Food(p));
        self.res()
    }
    fn toy(&mut self, o: OrganismId) -> Result<WorldEntityId, GameAppShellError> {
        self.calls.push(Call::Toy(o));
        self.res()
    }
    fn roll(&mut self, id: WorldEntityId, off: [f32; 2]) -> Result<(), GameAppShellError> {
        Ok(self.world.nudge_player_ball(id, off)?)
    }
    fn care(
        &mut self,
        o: OrganismId,
        p: Vec3f,
        k: alife_world::PlayerInteractionV1,
    ) -> Result<alife_world::PlayerInteractionQueueOutcomeV1, GameAppShellError> {
        self.calls.push(Call::Care(o, p, k));
        self.res()?;
        Ok(self.world.queue_player_interaction_v1(o, p, k)?)
    }
}

#[derive(Resource, Default)]
struct WorldReaderRuns(u32);
fn world_reader(mut runs: ResMut<WorldReaderRuns>) {
    runs.0 += 1;
}

fn input_app() -> App {
    let mut app = App::new();
    app.insert_resource(ux())
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<Messages<MouseWheel>>()
        .init_resource::<menu::MenuState>()
        .init_resource::<god_hand::HandInteraction>()
        .init_resource::<WorldReaderRuns>();
    app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&authoritative_world()).unwrap());
    spawn(app.world_mut());
    app.add_systems(
        Update,
        (collect_input, menu::handle_input, world_reader.run_if(world_input_allowed).run_if(menu::world_input_allowed))
            .chain(),
    );
    app
}

fn action_entity(world: &mut World, action: Action) -> Entity {
    world.query::<(Entity, &Action)>().iter(world).find_map(|(e, a)| (*a == action).then_some(e)).unwrap()
}

#[test]
fn care_target_and_dispatcher_enforce_live_world_authority_and_rejections() {
    let mut port = TestPort::new();
    let stable = port.world.entity_id("agent").unwrap();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(stable)));
    let moved = Vec3f::new(1.25, 2.5, 0.0);
    port.world.editor_move_object(stable, moved).unwrap();
    assert_eq!(care_target(&port.world, selected), Some((OrganismId(1), moved)));
    assert_eq!(care_target(&port.world, None), None);

    for (action, expected) in [
        (Action::Food, Evidence::Placed(WorldEntityId(41))),
        (Action::Pet, Evidence::Queued),
        (Action::Toy, Evidence::Placed(WorldEntityId(41))),
        (Action::Praise, Evidence::Queued),
        (Action::Scold, Evidence::Queued),
        (Action::Slap, Evidence::Queued),
    ] {
        assert_eq!(dispatch_core_with_feed(&mut port, action, selected, None).unwrap(), expected);
        port.reject = true;
        assert!(dispatch_core_with_feed(&mut port, action, selected, None).is_err());
        port.reject = false;
    }
    assert!(dispatch_core_with_feed(&mut port, Action::Speech, selected, None).is_err());

    let mut dead = port.world.organism_registry().get(OrganismId(1)).unwrap().clone();
    dead.mark_dead(Tick::ZERO).unwrap();
    port.world.replace_organism_record_exact(dead).unwrap();
    assert_eq!(care_target(&port.world, selected), None);
    assert!(dispatch_core_with_feed(&mut port, Action::Pet, selected, None).is_err());
}

#[test]
fn collect_input_captures_hover_press_wheel_and_prevents_repeat_drag_dispatch() {
    let mut app = input_app();
    app.update();
    let floor = Some(Vec3::new(93., 10., 183.));
    app.world_mut().resource_mut::<god_hand::HandInteraction>().ground = floor;
    let hover = |w: &World| hovered_ground(w.get_resource::<State>(), w.resource::<god_hand::HandInteraction>());
    assert_eq!(hover(app.world()), floor);
    let entity = action_entity(app.world_mut(), Action::Pet);
    app.world_mut().entity_mut(entity).insert(UiPointer::Hovered);
    app.world_mut().resource_mut::<Messages<MouseWheel>>().write(MouseWheel {
        phase: bevy::input::touch::TouchPhase::Moved,
        unit: MouseScrollUnit::Line,
        x: 0.0,
        y: 1.0,
        window: Entity::PLACEHOLDER,
    });
    let before = app.world().resource::<WorldReaderRuns>().0;
    app.update();
    assert!(app.world().resource::<State>().captured && app.world().resource::<Messages<MouseWheel>>().is_empty());
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
    assert_eq!(hover(app.world()), None);
    assert_eq!(app.world().resource::<god_hand::HandInteraction>().ground, floor);

    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.world_mut().entity_mut(entity).insert(UiPointer::Pressed);
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(41));
    app.update();
    assert_eq!(app.world_mut().resource_mut::<State>().take_pending(), Some(Action::Pet));
    assert_eq!(app.world().resource::<god_hand::HandInteraction>().held, None);

    // Dragging across buttons while held does not fire another action
    let toy = action_entity(app.world_mut(), Action::Toy);
    app.world_mut().entity_mut(entity).insert(UiPointer::None);
    app.world_mut().entity_mut(toy).insert(UiPointer::Pressed);
    app.update();
    assert_eq!(app.world_mut().resource_mut::<State>().take_pending(), None);

    app.world_mut().entity_mut(toy).insert(UiPointer::None);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    app.update();
    assert!(!app.world().resource::<State>().captured);
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, before + 1);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn dock_capture_ends_a_lead_even_before_runtime_returns_but_keeps_a_carry() {
    let mut app = input_app();
    let w = app.world_mut();
    let mut telemetry = crate::GpuBrainAuthorityTelemetry::pending("N2048");
    telemetry.authoritative = true;
    w.insert_resource(ProductionGpuBrainAuthorityResource { telemetry });
    let mut window = Window { focused: true, ..default() };
    window.set_cursor_position(Some(Vec2::splat(50.)));
    w.spawn((window, PrimaryWindow));
    let button = action_entity(w, Action::Pet);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
    let id = WorldEntityId(41);
    w.resource_mut::<god_hand::HandInteraction>().leading = Some(id);
    collect_input(w);
    god_hand::release_interrupted_lead(w);
    assert_eq!(w.resource::<god_hand::HandInteraction>().leading, Some(id));
    w.entity_mut(button).insert(UiPointer::Hovered);
    collect_input(w);
    assert!(w.resource::<State>().captured);
    god_hand::release_interrupted_lead(w);
    assert!(w.resource::<god_hand::HandInteraction>().leading.is_none());
    assert!(w.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Right));
    w.resource_mut::<god_hand::HandInteraction>().held = Some(id);
    collect_input(w);
    god_hand::release_interrupted_lead(w);
    assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(id));
}

#[test]
fn outside_press_closes_the_satchel_without_also_picking_the_island() {
    let mut app = input_app();
    app.world_mut().resource_mut::<State>().drawer.open = true;
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    let dock = app.world().resource::<State>();
    assert!(!dock.drawer.open && dock.captured);
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, 0);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().reset_all();
    app.update();
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, 1);
}

#[test]
fn dragging_across_care_does_not_drop_the_item_and_inventory_owns_escape() {
    let mut app = input_app();
    let button = action_entity(app.world_mut(), Action::Pet);
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(41));
    app.world_mut().entity_mut(button).insert(UiPointer::Hovered);
    app.update();
    assert_eq!(app.world().resource::<god_hand::HandInteraction>().held, Some(WorldEntityId(41)));
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = None;
    app.world_mut().entity_mut(button).insert(UiPointer::None);
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyX);
    app.update();
    assert!(app.world().resource::<State>().drawer.open);
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    app.update();
    assert!(!app.world().resource::<State>().drawer.open);
    assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
}

#[test]
#[cfg(feature = "gpu-runtime")]
fn satchel_owns_escape_between_ticks_even_when_the_cursor_is_over_the_world() {
    let mut app = input_app();
    app.init_resource::<status_hud::HudInput>()
        .add_message::<bevy::input::keyboard::KeyboardInput>()
        .insert_resource(ProductionGpuBrainTickScheduleResource::new(0));
    app.world_mut().spawn((Window { focused: true, ..default() }, PrimaryWindow));
    let key = |app: &mut App, code| {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.reset_all();
        keys.press(code);
    };
    key(&mut app, KeyCode::KeyX);
    app.update();
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
    app.update();
    assert!(app.world().resource::<State>().drawer.open);
    assert!(!app.world().resource::<State>().captured);
    key(&mut app, KeyCode::Escape);
    assert!(!try_hud_input_between_ticks(app.world_mut()), "menu took the satchel's Escape");
    app.update();
    assert!(!app.world().resource::<State>().drawer.open);
    assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
    assert!(!app.world().resource::<State>().captured);
    key(&mut app, KeyCode::Escape);
    assert!(try_hud_input_between_ticks(app.world_mut()), "closed satchel still took Escape");
}

#[test]
fn desktop_shortcuts_leave_care_and_menu_alone_and_escape_closes_one_layer() {
    let mut app = input_app();
    app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    let keys = |app: &mut App, press: &[KeyCode]| {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.reset_all();
        for key in press {
            kb.press(*key);
        }
    };
    for key in [KeyCode::KeyE, KeyCode::KeyX, KeyCode::KeyM, KeyCode::KeyL, KeyCode::F6] {
        keys(&mut app, &[KeyCode::ControlLeft, key]);
        app.update();
        let dock = app.world().resource::<State>();
        assert!(!dock.feed_open && !dock.drawer.open, "Ctrl+{key:?} opened a tool");
        assert!(!menu::is_open(app.world().resource::<menu::MenuState>()), "Ctrl+{key:?} opened a menu");
    }
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
    keys(&mut app, &[KeyCode::KeyE]);
    app.update();
    assert!(app.world().resource::<State>().feed_open);
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(!app.world().resource::<State>().feed_open);
    assert!(app.world().resource::<Fvr05ProductionUxStateResource>().show_help);
    assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
    app.world_mut().resource_mut::<State>().garden_armed = true;
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(!app.world().resource::<State>().garden_armed);
    assert!(app.world().resource::<Fvr05ProductionUxStateResource>().show_help);
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(!app.world().resource::<Fvr05ProductionUxStateResource>().show_help);
    assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(menu::is_open(app.world().resource::<menu::MenuState>()));
}

#[test]
fn changing_world_tool_discards_a_stale_offer_and_planting_gesture() {
    let mut s = State {
        feed_open: true,
        pending: Some(Action::Pet),
        feed_choice: Some(BASKET[0].1),
        feed_aim: Some(reference(StableVoxelRefKind::Creature, Some(WorldEntityId(1)))),
        garden_armed: true,
        garden_ground_click: true,
        garden_pending: true,
        ..default()
    };
    s.drawer.open = true;
    s.put_away();
    assert!(s.take_pending().is_none() && s.take_feed_choice().is_none());
    assert!(!s.garden_armed && !s.garden_ground_click && !s.garden_pending);
    assert!(!s.feed_open && s.feed_aim.is_none() && !s.drawer.open);
}

#[test]
fn hovering_the_apple_never_covers_the_open_basket_with_a_feed_label() {
    let mut app = layout_app(Vec2::new(1280., 720.));
    app.add_systems(PostUpdate, parchment::sync_tooltips);
    let w = app.world_mut();
    let tip = w
        .query::<(&CareTooltip, &ChildOf)>()
        .iter(w)
        .find_map(|(hint, parent)| (hint.0 == Action::Food).then_some(parent.parent()))
        .unwrap();
    let apple = w.get::<ChildOf>(tip).unwrap().parent();
    w.entity_mut(apple).insert(UiPointer::Hovered);
    for open in [false, true, false] {
        app.world_mut().resource_mut::<State>().feed_open = open;
        sync(app.world_mut());
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(tip).unwrap(),
            if open { Visibility::Hidden } else { Visibility::Inherited }
        );
    }
}

#[test]
fn ceramic_controls_fit_small_and_large_viewports() {
    for size in [Vec2::new(360., 640.), Vec2::new(1280., 720.), Vec2::new(1920., 1080.)] {
        let mut app = layout_app(size);
        app.world_mut().resource_mut::<State>().drawer.open = true;
        sync(app.world_mut());
        app.update();
        let w = app.world_mut();
        let slots = w.query_filtered::<&ComputedNode, With<ReliefKey>>().iter(w).map(|n| n.size()).collect::<Vec<_>>();
        assert_eq!(slots.len(), 9);
        assert!(slots.iter().all(|v| v.x >= 28. && (v.x - v.y).abs() <= 1.));
        assert!(slots.iter().map(|s| s.x).sum::<f32>() < dock_size(size).x);
    }
}

#[test]
fn food_choices_show_their_traits_and_follow_the_last_input_device() {
    for (keys, expected) in [(vec![KeyCode::Enter], 1), (vec![KeyCode::ArrowRight, KeyCode::Enter], 2), (vec![], 1)] {
        let mut app = input_app();
        app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
        let w = app.world_mut();
        let button = w
            .query::<(Entity, &FeedChoice, &AccessibilityNode)>()
            .iter(w)
            .find_map(|(entity, choice, label)| {
                let (name, _, detail) = BASKET[choice.0];
                assert_eq!(label.label(), Some(name));
                assert_eq!(label.description(), Some(detail));
                (choice.0 == 1).then_some(entity)
            })
            .unwrap();
        w.resource_mut::<State>().feed_open = true;
        w.entity_mut(button).insert(UiPointer::Hovered);
        collect_input(w);
        assert_eq!(w.resource::<State>().feed_focus, 1);
        if keys.is_empty() {
            w.entity_mut(button).insert(UiPointer::Pressed);
            w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        } else {
            for key in keys {
                w.resource_mut::<ButtonInput<KeyCode>>().press(key);
                collect_input(w);
                w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
            }
        }
        if w.resource::<State>().feed_open {
            collect_input(w);
        }
        assert_eq!(w.resource_mut::<State>().take_feed_choice().unwrap().0, BASKET[expected].1);
        assert!(!w.resource::<State>().feed_open);
    }
}

#[test]
fn keyboard_food_basket_cancels_planting_and_blocks_camera_keys() {
    let mut app = input_app();
    app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    app.world_mut().resource_mut::<State>().garden_armed = true;
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(41));
    let key = settings_runtime::bindable_to_keycode(Action::Food.binding().default_slot().primary.unwrap());
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
    app.update();
    let dock = app.world().resource::<State>();
    assert!(dock.feed_open && dock.captured && !dock.camera_keys_allowed() && !dock.garden_armed);
    assert_eq!(app.world().resource::<god_hand::HandInteraction>().held, None);

    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.update();
    let dock = app.world().resource::<State>();
    assert!(!dock.feed_open && dock.camera_keys_allowed() && !dock.garden_ground_click);
}

#[test]
fn escape_cancels_food_move_and_menu_captures_until_release() {
    let mut app = input_app();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(WorldEntityId(1))));
    app.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: selected, selected });
    app.update();
    let before = app.world().resource::<WorldReaderRuns>().0;
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().pending_food_move = Some(WorldEntityId(41));
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    app.update();
    assert!(menu::is_open(app.world().resource::<menu::MenuState>()));
    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().pending_food_move, None);
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);

    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
    app.update();
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    app.update();
    assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
    app.update();
    assert!(!menu::is_captured(app.world().resource::<menu::MenuState>()));
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, before + 1);
}

#[test]
fn care_while_asleep_explains_the_interruption_and_queues_nothing() {
    use alife_core::BodyEventDelta;
    let mut port = TestPort::new();
    let stable = port.world.entity_id("agent").unwrap();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(stable)));
    let events = BTreeMap::from([(1, BodyEventDelta { sleep_recovery: 1., ..BodyEventDelta::zero() })]);
    port.world.try_advance_tick_with_body_events(&events).unwrap();
    assert!(port.world.organism_registry().get(OrganismId(1)).unwrap().biochemistry().body.sleeping);
    let before = port.world.canonical_signature_digest().unwrap();
    for action in [Action::Praise, Action::Scold, Action::Pet] {
        assert_eq!(dispatch_core_with_feed(&mut port, action, selected, None).unwrap(), Evidence::Asleep);
    }
    assert_eq!(port.world.canonical_signature_digest().unwrap(), before);
    assert!(port.world.last_player_care(OrganismId(1)).is_none());
}

#[test]
fn vocal_source_override_honors_real_source_while_direct_care_stays_accessible() {
    let mut port = TestPort::new();
    let stable = port.world.entity_id("agent").unwrap();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(stable)));
    let real_source = Vec3f::new(3.0, 0.0, 0.0);

    // Explicit real source is forwarded instead of bypassing via actor's own position.
    assert_eq!(
        dispatch_core_with_feed_and_source(&mut port, Action::Praise, selected, None, Some(real_source)).unwrap(),
        Evidence::Queued
    );
    assert_eq!(
        port.calls.last(),
        Some(&Call::Care(OrganismId(1), real_source, alife_world::PlayerInteractionV1::Praise))
    );

    // Without a world pointer source (dock / AccessKit / direct hand care), creature position works.
    assert_eq!(
        dispatch_core_with_feed_and_source(&mut port, Action::Pet, selected, None, None).unwrap(),
        Evidence::Queued
    );
    assert_eq!(port.calls.last(), Some(&Call::Care(OrganismId(1), Vec3f::ZERO, alife_world::PlayerInteractionV1::Pet)));
}

fn serving_rock(world: &mut HeadlessWorld, label: &str, position: Vec3f, radius: f32) -> WorldEntityId {
    world
        .editor_spawn_object(alife_world::WorldEditorSpawnSpec {
            label: label.into(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position,
            nutrition: 0.,
            hazard_pain: 0.,
            radius,
            token_id: None,
        })
        .unwrap()
}

#[test]
fn harvest_requires_a_clear_approach_before_moving_the_picked_pear() {
    let mut world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    let bed = VoxelTileCoord::new(4, 4);
    world.tend_orchard(bed).unwrap();
    for _ in 0..440 {
        world.try_advance_tick().unwrap();
    }
    let alife_world::orchard::OrchardReceipt::Picked(pear) = world.tend_orchard(bed).unwrap() else {
        panic!("expected ripe fruit");
    };
    let original = world.entity(pear).unwrap().position;
    let start = world.entity(id).unwrap().position;
    let first = VoxelTileCoord::new(1, 0);
    assert_eq!(harvest_tile(&world, id), Some(first));

    // The forward tile is valid soil, but a rock bisects the walk to it.
    serving_rock(&mut world, "midway", Vec3f::new(0.75, 0.25, 0.), 0.2);
    serving_rock(&mut world, "left", Vec3f::new(-0.5, 1.5, 0.), 0.2);
    serving_rock(&mut world, "right", Vec3f::new(-0.5, -1.5, 0.), 0.2);
    let last = serving_rock(&mut world, "last gap", Vec3f::new(0.5, -0.5, 0.), 0.2);
    let across = world.orchard_fruit_landing(id, first).unwrap();
    assert!(!world.route_segment_is_clear(start, across));
    assert_eq!(harvest_tile(&world, id), None);
    assert_eq!(world.entity(pear).unwrap().position, original);
    assert_eq!(world.orchard_offering(id), Some(pear));

    world.editor_remove_object(last).unwrap();
    let tile = harvest_tile(&world, id).unwrap();
    assert_eq!(tile, VoxelTileCoord::new(0, -1));
    assert_eq!(world.offer_orchard_fruit(id, tile).unwrap(), pear);
    let placed = world.entity(pear).unwrap();
    assert_eq!(placed.position, Vec3f::new(0.5, -0.5, 0.));
    assert!(world.route_segment_is_clear(start, placed.position));
    assert!(!placed.consumed);
}

#[test]
fn harvest_tries_the_next_clear_tile_when_the_first_is_too_close_to_rock() {
    let mut world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    let t = harvest_tile(&world, id).unwrap();
    serving_rock(&mut world, "rock by the serving spot", Vec3f::new(t.x as f32 + 1.6, t.z as f32 + 0.5, 0.0), 0.8);
    assert!(tile_accepts_offering(&world, t));
    assert!(world.orchard_fruit_landing(id, t).is_none());
    let clear = harvest_tile(&world, id).unwrap();
    assert_ne!(t, clear);
    assert!(world.orchard_fruit_landing(id, clear).is_some());
}

#[test]
fn basket_skips_the_kiln_but_keeps_explicit_aim_and_dispatches_the_preview() {
    let mut port = TestPort::new();
    port.world.enable_island_v2_for_new_game().unwrap();
    let id = port.world.entity_id("agent").unwrap();
    // Reproduce the recorded forward tile inside the nursery Kiln.
    port.world.editor_move_object(id, Vec3f::new(95.08, 0., 184.92)).unwrap();
    let start = port.world.entity(id).unwrap().position;
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(id)));
    let first = near_creature(start.x, start.z, 0.).next().unwrap();
    assert_eq!(first, VoxelTileCoord::new(96, 184));
    let fixture = alife_world::sanctuary::Building::Kiln;
    let kiln = port.world.building_position(fixture);
    assert!((kiln.x - 96.5).hypot(kiln.z - 184.5) < 0.6);
    let ground = StableVoxelObjectRef {
        tile: Some(first),
        chunk: VoxelChunkCoord::for_tile(16, first),
        ..reference(StableVoxelRefKind::Tile, None)
    };
    assert_eq!(contextual_target(Action::Food, selected, Some(ground), None, &port.world), Some(ground));

    let dock = State { feed_open: true, ..default() };
    let preview = food_destination(&dock, selected, None, &port.world).unwrap();
    assert_eq!(preview, VoxelTileCoord::new(95, 185));
    let target = contextual_target(Action::Food, selected, None, None, &port.world);
    dispatch_core_with_feed(&mut port, Action::Food, target, Some(BASKET[0].1)).unwrap();
    let [Call::Food(at)] = port.calls.as_slice() else { panic!() };
    let gift = port.world.spawn_player_food(*at, BASKET[0].1).unwrap();
    let placed = port.world.entity(gift).unwrap().position;
    assert_eq!((placed.x, placed.z), (95.5, 185.5));
    assert_eq!(port.world.grounded_unladen_endpoint(start, placed), Some(placed));

    // Use the production encounter view to check lateral separation as well
    // as physical clearance. Neither the marker nor the fruit needs a lift.
    let body = world_position_for_render(start, true);
    let view = encounter_camera(island::field_view(body), body, 0., 1.);
    let right = *view.right();
    let offset = world_position_for_render(placed, true) - world_position_for_render(kiln, true);
    assert!(offset.dot(right).abs() > fixture.radius() + port.world.entity(gift).unwrap().radius);
}

#[test]
fn pavilion_offers_skip_the_east_bench_but_keep_the_aisle_and_explicit_aim() {
    let mut port = TestPort::new();
    port.world.enable_island_v2_for_new_game().unwrap();
    let id = port.world.entity_id("agent").unwrap();
    let bench = VoxelTileCoord::new(98, 185);
    let aisle = VoxelTileCoord::new(97, 186);
    // The recorded recipient was on (97,186). Soil and masonry alone
    // admit the pear at (98.5,185.5), against the end of the east bench.
    port.world.editor_move_object(id, Vec3f::new(97.5, 0., 186.5)).unwrap();
    let start = port.world.entity(id).unwrap().position;
    assert!(tile_accepts_offering(&port.world, bench));
    assert!(port.world.grounded_unladen_endpoint(start, Vec3f::new(98.5, start.y, 185.5)).is_some());
    for tile in [bench, VoxelTileCoord::new(98, 187)] {
        assert!(!clear_basket_spot(&port.world, start, tile));
        assert!(port.world.orchard_fruit_landing(id, tile).is_none());
    }

    // Face the same bench tile head-on so both searches must skip it.
    port.world.editor_move_object(id, Vec3f::new(97.15, 0., 185.92)).unwrap();
    assert_eq!(near_creature(97.15, 185.92, 0.).next(), Some(bench));
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(id)));
    let ground = StableVoxelObjectRef {
        tile: Some(bench),
        chunk: VoxelChunkCoord::for_tile(16, bench),
        ..reference(StableVoxelRefKind::Tile, None)
    };
    assert_eq!(contextual_target(Action::Food, selected, Some(ground), None, &port.world), Some(ground));
    let target = contextual_target(Action::Food, selected, None, None, &port.world);
    assert_eq!(food_tile(target), Some(aisle));
    assert_eq!(harvest_tile(&port.world, id), Some(aisle));
    dispatch_core_with_feed(&mut port, Action::Food, target, Some(BASKET[0].1)).unwrap();
    let [Call::Food(at)] = port.calls.as_slice() else { panic!() };
    let gift = port.world.spawn_player_food(*at, BASKET[0].1).unwrap();
    let placed = port.world.entity(gift).unwrap().position;
    assert_eq!((placed.x, placed.z), (97.5, 186.5));
}

#[test]
fn basket_skips_a_clear_endpoint_across_a_rock() {
    let world = HeadlessScenarioBuilder::new(21).obstacle("rock", Vec3f::new(0.75, 0.25, 0.), 0.2).build().unwrap();
    let first = VoxelTileCoord::new(1, 0);
    assert!(tile_accepts_offering(&world, first));
    assert!(!clear_basket_spot(&world, Vec3f::ZERO, first));
    assert!(clear_basket_spot(&world, Vec3f::ZERO, VoxelTileCoord::new(-1, 0)));
}

#[test]
fn basket_refuses_when_the_studio_covers_every_nearby_tile() {
    let mut port = TestPort::new();
    port.world.enable_island_v2_for_new_game().unwrap();
    let village = port.world.village_snapshot();
    let studio = village.pieces.values().find(|p| p.kind == "studio").unwrap();
    let id = port.world.entity_id("agent").unwrap();
    port.world.editor_move_object(id, Vec3f::new(studio.x, 0., studio.z)).unwrap();
    let dock = State { feed_open: true, ..default() };
    assert_eq!(food_destination(&dock, None, Some(id), &port.world), None);
    let target = contextual_target(Action::Food, None, None, Some(id), &port.world);
    assert!(dispatch_core_with_feed(&mut port, Action::Food, target, Some(BASKET[0].1)).is_err());
    assert!(port.calls.is_empty());
}

#[test]
fn basket_previews_the_saved_key_aim_or_mouse_selection_and_dispatch_rechecks_it() {
    let mut app = input_app();
    let w = app.world_mut();
    w.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    let mut port = TestPort::new();
    let ground = reference(StableVoxelRefKind::Tile, None);
    let selected = Some(reference(StableVoxelRefKind::Creature, port.world.entity_id("agent")));
    w.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: Some(ground), selected });
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyE);
    collect_input(w);
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = None;
    assert_eq!(food_destination(w.resource::<State>(), selected, None, &port.world), ground.tile);
    let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
    keys.reset_all();
    keys.press(KeyCode::ArrowRight);
    keys.press(KeyCode::Enter);
    collect_input(w);
    let (variety, aim) = w.resource_mut::<State>().take_feed_choice().unwrap();
    assert_eq!((variety, aim), (BASKET[1].1, Some(ground)));
    let target = contextual_target(Action::Food, selected, aim, None, &port.world);
    dispatch_core_with_feed(&mut port, Action::Food, target, Some(variety)).unwrap();
    assert_eq!(port.calls, [Call::Food(Vec3f::new(4.5, 7.5, 0.))]);

    w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = Some(ground);
    let button = action_entity(w, Action::Food);
    w.entity_mut(button).insert(UiPointer::Pressed);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    collect_input(w);
    let dock = w.resource::<State>();
    assert!(dock.feed_open && dock.feed_aim.is_none());
    let agent = port.world.entity_id("agent");
    let before = food_destination(dock, selected, None, &port.world).unwrap();
    assert_ne!(Some(before), ground.tile);
    assert_eq!(Some(before), food_destination(dock, None, agent, &port.world));
    port.world.editor_move_object(agent.unwrap(), Vec3f::new(12., 12., 0.)).unwrap();
    let after = food_destination(dock, None, agent, &port.world).unwrap();
    assert_ne!(after, before);
    assert_eq!(Some(after), food_destination(dock, selected, None, &port.world));
    assert_eq!(food_destination(dock, None, None, &port.world), None);
}

#[test]
fn basket_retarget_hint_replaces_the_placement_prompt_and_respects_interruptions() {
    let mut app = layout_app(Vec2::new(1280., 720.));
    let w = app.world_mut();
    let visible = |w: &mut World| {
        let (node, label) = w.query_filtered::<(&Node, &AccessibilityNode), With<FeedHint>>().single(w).unwrap();
        assert_eq!(node.display == Display::None, label.is_hidden());
        node.display == Display::Flex
    };
    w.resource_mut::<State>().feed_open = true;
    sync(w);
    assert!(visible(w));
    assert!(!w.query::<&Text>().iter(w).any(|text| text.0.starts_with("Click a food")));
    w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
    sync(w);
    assert!(!visible(w));
    w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
    let mut settings = settings_runtime::tests::test_state(&std::env::temp_dir());
    settings.draft.gameplay.contextual_hints = false;
    settings.applied.gameplay.contextual_hints = false;
    w.insert_resource(settings);
    sync(w);
    assert!(!visible(w));
    w.remove_resource::<settings_runtime::PlayerSettingsState>();
    sync(w);
    assert!(visible(w));
    w.resource_mut::<State>().put_away();
    sync(w);
    assert!(!visible(w));
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn basket_ring_follows_tile_centers_on_terrain_reuses_assets_and_clears() {
    use bevy::mesh::VertexAttributeValues;
    let mut w = World::new();
    w.init_resource::<Assets<Mesh>>();
    w.init_resource::<Assets<StandardMaterial>>();
    let terrain = alife_world::island_v2_terrain();
    let mut surface = creature_grounding::RenderedTerrainSurface::from_meshes(std::iter::empty(), 1.);
    surface.set_surface(Some(terrain.surface().clone()));
    w.insert_resource(surface);
    let tile = VoxelTileCoord::new(4, 7);
    island_feedback::sync_basket(&mut w, Some(tile));
    let (entity, mesh) = w.query::<(Entity, &Mesh3d)>().single(&w).unwrap();
    let handle = mesh.0.clone();
    let pick = w.get::<bevy::picking::Pickable>(entity).unwrap();
    assert!(!pick.should_block_lower && !pick.is_hoverable);
    // An unchanged destination must leave the existing culling bounds intact.
    use bevy::camera::primitives::Aabb;
    w.entity_mut(entity).insert(Aabb::from_min_max(Vec3::ZERO, Vec3::ONE));
    for x in [4, 9] {
        island_feedback::sync_basket(&mut w, Some(VoxelTileCoord::new(x, 7)));
        assert_eq!(w.get::<Mesh3d>(entity).unwrap().0, handle);
        assert_eq!(w.get::<Aabb>(entity).is_some(), x == 4);
        let meshes = w.resource::<Assets<Mesh>>();
        let mesh = meshes.get(&handle).unwrap();
        let Some(VertexAttributeValues::Float32x3(points)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { panic!() };
        let p = Vec3::from_array(points[0]);
        let q = Vec3::from_array(points[points.len() / 2 - 1]);
        assert!(((p + q) * 0.5).xz().distance(Vec2::new(x as f32 + 0.5, 7.5)) < 0.001);
        assert!((p.y - terrain.surface().height(p.x, p.z).unwrap() - 0.055).abs() < 0.001);
        assert_eq!(meshes.len(), 1);
        assert_eq!(w.resource::<Assets<StandardMaterial>>().len(), 1);
    }
    island_feedback::sync_basket(&mut w, None);
    assert!(w.get::<Mesh3d>(entity).is_none());
}

#[test]
fn feed_contextual_target_resolves_bogus_hover_only_for_selected_creature_and_never_redirects_explicit_placement() {
    let mut world = authoritative_world();
    let agent_id = world.entity_id("agent").unwrap();
    world
        .editor_spawn_object(alife_world::WorldEditorSpawnSpec {
            label: "rock".into(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position: Vec3f::new(10.5, 10.5, 0.0),
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.8,
            token_id: None,
        })
        .unwrap();
    let tile_ref = |x, z| StableVoxelObjectRef {
        kind: StableVoxelRefKind::Tile,
        stable_id: None,
        chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(x, z)),
        tile: Some(VoxelTileCoord::new(x, z)),
    };
    let creature_ref = reference(StableVoxelRefKind::Creature, Some(agent_id));
    let valid_tile = tile_ref(4, 7);
    let blocked_tile = tile_ref(10, 10);
    let mut dock = State { feed_open: true, feed_aim: Some(blocked_tile), ..default() };
    assert_eq!(food_destination(&dock, Some(valid_tile), Some(agent_id), &world), None);
    dock.feed_aim = None;
    assert_eq!(food_destination(&dock, Some(blocked_tile), Some(agent_id), &world), None);

    // Selected living creature + bogus/blocked hover falls back to creature's offering tile.
    let fallback = contextual_target(Action::Food, Some(creature_ref), Some(blocked_tile), None, &world);
    assert_eq!(fallback.and_then(|r| r.stable_id), Some(agent_id));

    // Selected living creature + valid ground hover places at the aimed ground tile.
    assert_eq!(contextual_target(Action::Food, Some(creature_ref), Some(valid_tile), None, &world), Some(valid_tile));

    // Explicit blocked ground selection never silently redirects to a followed creature.
    assert_eq!(contextual_target(Action::Food, Some(blocked_tile), None, Some(agent_id), &world), None);

    // Unguided blocked hover with no selected creature never silently redirects to a followed creature.
    assert_eq!(contextual_target(Action::Food, None, Some(blocked_tile), Some(agent_id), &world), None);

    // Explicit blocked hover with an older selected valid tile never silently redirects to the old tile.
    assert_eq!(contextual_target(Action::Food, Some(valid_tile), Some(blocked_tile), None, &world), None);

    // Explicit valid ground selection places directly at that tile.
    assert_eq!(contextual_target(Action::Food, Some(valid_tile), None, Some(agent_id), &world), Some(valid_tile));
}
