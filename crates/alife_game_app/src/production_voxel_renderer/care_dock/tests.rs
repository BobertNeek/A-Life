//! Actual CPU UiSurface layout and frontend contract tests, not screenshots.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord};
use bevy::app::{HierarchyPropagatePlugin, PostUpdate, PropagateSet};
use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
use bevy::ecs::message::Messages;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::ui::update::propagate_ui_target_cameras;
use bevy::ui::{
    ui_layout_system, ui_surface::UiSurface, ComputedUiRenderTargetInfo, ComputedUiTargetCamera,
    UiScale,
};
use serde_json::json;
#[cfg(not(feature = "gpu-runtime"))]
use serde_json::Value;

fn authoritative_world() -> HeadlessWorld {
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
    let chemistry =
        alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(organism, entity, genome, phenotype, chemistry, Tick::ZERO)
                .unwrap(),
        )
        .unwrap();
    world
}
fn reference(kind: StableVoxelRefKind, id: Option<WorldEntityId>) -> StableVoxelObjectRef {
    let tile = VoxelTileCoord::new(4, 7);
    StableVoxelObjectRef {
        kind,
        stable_id: id,
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    }
}

// UI-only resource metadata; this does not construct or select a GPU runtime.
fn ux() -> Fvr05ProductionUxStateResource {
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
pub(crate) fn layout_app(size: Vec2) -> App {
    let mut app = App::new();
    app.add_plugins(HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(
        PostUpdate,
    ));
    app.add_plugins(HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(
        PostUpdate,
    ));
    app.init_resource::<UiScale>()
        .init_resource::<UiSurface>()
        .init_resource::<bevy::text::TextPipeline>()
        .init_resource::<bevy::text::CosmicFontSystem>()
        .init_resource::<bevy::text::SwashCache>();
    app.add_systems(
        PostUpdate,
        (ApplyDeferred, propagate_ui_target_cameras, ui_layout_system).chain(),
    );
    app.configure_sets(
        PostUpdate,
        PropagateSet::<ComputedUiTargetCamera>::default()
            .after(propagate_ui_target_cameras)
            .before(ui_layout_system),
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
                target_info: Some(RenderTargetInfo {
                    physical_size: size.as_uvec2(),
                    scale_factor: 1.0,
                }),
                ..default()
            },
            viewport: Some(Viewport {
                physical_size: size.as_uvec2(),
                ..default()
            }),
            ..default()
        },
    ));
    app.world_mut().spawn((
        Window {
            resolution: (size.x as u32, size.y as u32).into(),
            ..default()
        },
        PrimaryWindow,
    ));
    app.insert_resource(ux())
        .insert_resource(Fvr03ProductionVoxelSelectionResource {
            hovered: None,
            selected: None,
        });
    spawn(app.world_mut());
    sync(app.world_mut());
    app
}
#[test]
fn care_target_uses_current_living_canonical_world_object_position() {
    let mut world = authoritative_world();
    let stable = world.entity_id("agent").unwrap();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(stable)));
    assert_eq!(
        care_target(&world, selected),
        Some((OrganismId(1), Vec3f::ZERO))
    );
    let moved = Vec3f::new(1.25, 2.5, 0.0);
    world.editor_move_object(stable, moved).unwrap();
    assert_eq!(
        care_target(&world, selected),
        Some((OrganismId(1), moved)),
        "stale selected tile is not the source position"
    );
    assert_eq!(care_target(&world, None), None);
    for id in [
        WorldEntityId(0),
        WorldEntityId(u64::MAX),
        world.entity_id("food").unwrap(),
        world.entity_id("unregistered").unwrap(),
    ] {
        assert_eq!(
            care_target(
                &world,
                Some(reference(StableVoxelRefKind::Creature, Some(id)))
            ),
            None
        );
    }
    let mut dead = world
        .organism_registry()
        .get(OrganismId(1))
        .unwrap()
        .clone();
    dead.mark_dead(Tick::ZERO).unwrap();
    world.replace_organism_record_exact(dead).unwrap();
    assert_eq!(care_target(&world, selected), None);
    let other = HeadlessScenarioBuilder::new(99)
        .food("same_numeric_id", Vec3f::ZERO, 0.5)
        .build()
        .unwrap();
    assert_eq!(
        care_target(&other, selected),
        None,
        "resolve against current world"
    );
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
    next_outcome: alife_world::PlayerInteractionQueueOutcomeV1,
}
impl TestPort {
    fn new() -> Self {
        Self {
            world: authoritative_world(),
            calls: vec![],
            reject: false,
            next_outcome: alife_world::PlayerInteractionQueueOutcomeV1::Queued,
        }
    }
    fn result(&self) -> Result<WorldEntityId, GameAppShellError> {
        if self.reject {
            Err(GameAppShellError::InvalidProductionFrontend {
                message: "world declined fixture".into(),
            })
        } else {
            Ok(WorldEntityId(41))
        }
    }
}
impl CarePort for TestPort {
    fn roll(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError> {
        Ok(self.world.roll_player_toy(id, offset)?)
    }
    fn world(&self) -> &HeadlessWorld {
        &self.world
    }
    fn food(&mut self, p: Vec3f) -> Result<WorldEntityId, GameAppShellError> {
        self.calls.push(Call::Food(p));
        self.result()
    }
    fn toy(&mut self, o: OrganismId) -> Result<WorldEntityId, GameAppShellError> {
        self.calls.push(Call::Toy(o));
        self.result()
    }
    fn care(
        &mut self,
        o: OrganismId,
        p: Vec3f,
        kind: alife_world::PlayerInteractionV1,
    ) -> Result<alife_world::PlayerInteractionQueueOutcomeV1, GameAppShellError> {
        self.calls.push(Call::Care(o, p, kind));
        self.result().map(|_| self.next_outcome)
    }
}
#[test]
fn dispatcher_preserves_canonical_sources_physical_ids_and_world_rejections() {
    let mut port = TestPort::new();
    let stable = port.world.entity_id("agent").unwrap();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(stable)));
    let source = Vec3f::new(1.25, 2.5, 0.0);
    port.world.editor_move_object(stable, source).unwrap();
    for (action, expected, call) in [
        (
            Action::Food,
            Evidence::Placed(WorldEntityId(41)),
            Call::Food(Vec3f::new(4.5, 7.5, 0.0)),
        ),
        (
            Action::Pet,
            Evidence::Queued,
            Call::Care(OrganismId(1), source, alife_world::PlayerInteractionV1::Pet),
        ),
        (
            Action::Toy,
            Evidence::Placed(WorldEntityId(41)),
            Call::Toy(OrganismId(1)),
        ),
        (
            Action::Praise,
            Evidence::Queued,
            Call::Care(
                OrganismId(1),
                source,
                alife_world::PlayerInteractionV1::Praise,
            ),
        ),
        (
            Action::Scold,
            Evidence::Queued,
            Call::Care(
                OrganismId(1),
                source,
                alife_world::PlayerInteractionV1::Scold,
            ),
        ),
        (
            Action::Slap,
            Evidence::Queued,
            Call::Care(
                OrganismId(1),
                source,
                alife_world::PlayerInteractionV1::Slap,
            ),
        ),
    ] {
        assert_eq!(
            dispatch_core(&mut port, action, selected).unwrap(),
            expected
        );
        assert_eq!(port.calls.last(), Some(&call));
        port.reject = true;
        assert!(dispatch_core(&mut port, action, selected)
            .unwrap_err()
            .to_string()
            .contains("world declined fixture"));
        port.reject = false;
    }
    let before = port.calls.len();
    for action in ACTIONS {
        assert!(dispatch_core(&mut port, action, None).is_err());
    }
    assert!(dispatch_core(&mut port, Action::Speech, selected).is_err());
    assert_eq!(port.calls.len(), before);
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
    app.insert_resource(
        LiveBrainPresentationFrameResource::from_authoritative_world(&authoritative_world())
            .unwrap(),
    );
    spawn(app.world_mut());
    app.add_systems(
        Update,
        (
            collect_input,
            menu::handle_input,
            world_reader
                .run_if(world_input_allowed)
                .run_if(menu::world_input_allowed),
        )
            .chain(),
    );
    app
}
fn action_entity(world: &mut World, action: Action) -> Entity {
    world
        .query::<(Entity, &Action)>()
        .iter(world)
        .find_map(|(e, a)| (*a == action).then_some(e))
        .unwrap()
}
#[test]
fn collected_pointer_care_resolves_dispatch_selection_and_rejects_retired_snapshot_targets() {
    #[derive(Debug, Clone, Copy)]
    enum Change {
        SelectOther,
        ClearSelection,
        Die,
        Retire,
    }
    for action in [
        Action::Food,
        Action::Pet,
        Action::Toy,
        Action::Praise,
        Action::Scold,
        Action::Slap,
    ] {
        for change in [
            Change::SelectOther,
            Change::ClearSelection,
            Change::Die,
            Change::Retire,
        ] {
            let mut port = TestPort::new();
            let first = port.world.entity_id("agent").unwrap();
            let other_organism = OrganismId(37);
            let second = port
                .world
                .spawn_social_agent(
                    "dispatch-target",
                    other_organism,
                    Vec3f::new(6.0, 2.0, 0.0),
                    0.0,
                )
                .unwrap();
            assert_ne!(
                second.raw(),
                other_organism.raw(),
                "body and organism IDs are separate domains"
            );
            let template = port
                .world
                .organism_registry()
                .get(OrganismId(1))
                .unwrap()
                .clone();
            port.world
                .register_organism_record(
                    WorldOrganismRecord::new(
                        other_organism,
                        second,
                        template.genome().clone(),
                        template.phenotype().clone(),
                        *template.biochemistry(),
                        Tick::ZERO,
                    )
                    .unwrap(),
                )
                .unwrap();
            let pressed_selection = Some(reference(StableVoxelRefKind::Creature, Some(first)));
            let mut app = input_app();
            app.insert_resource(Fvr03ProductionVoxelSelectionResource {
                hovered: None,
                selected: pressed_selection,
            });
            app.insert_resource(
                LiveBrainPresentationFrameResource::from_authoritative_world(&port.world).unwrap(),
            );
            app.world_mut()
                .resource_mut::<State>()
                .observe_selection(pressed_selection);
            app.world_mut()
                .resource_mut::<State>()
                .record(action, Evidence::Queued);
            let button = action_entity(app.world_mut(), action);
            app.world_mut()
                .entity_mut(button)
                .insert(Interaction::Pressed);
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            collect_input(app.world_mut());
            assert!(app.world().resource::<State>().captured);
            assert_eq!(app.world().resource::<State>().pending, Some(action));

            let moved = Vec3f::new(8.25, 3.5, 0.0);
            match change {
                Change::SelectOther => {
                    let mut current = reference(StableVoxelRefKind::Creature, Some(second));
                    current.tile = Some(VoxelTileCoord::new(9, 11));
                    app.world_mut()
                        .resource_mut::<Fvr03ProductionVoxelSelectionResource>()
                        .selected = Some(current);
                    port.world.editor_move_object(second, moved).unwrap();
                    assert_ne!(
                        app.world()
                            .resource::<LiveBrainPresentationFrameResource>()
                            .current
                            .object(second)
                            .unwrap()
                            .position,
                        moved
                    );
                }
                Change::ClearSelection => {
                    app.world_mut()
                        .resource_mut::<Fvr03ProductionVoxelSelectionResource>()
                        .selected = None;
                }
                Change::Die | Change::Retire => {
                    let mut dead = template;
                    dead.mark_dead(Tick::ZERO).unwrap();
                    port.world.replace_organism_record_exact(dead).unwrap();
                    if matches!(change, Change::Retire) {
                        port.world
                            .link_birth_manifest(
                                OrganismId(1),
                                alife_core::Blake3Digest::from_bytes([1; 32]),
                            )
                            .unwrap();
                        port.world
                            .link_life_manifest(
                                OrganismId(1),
                                alife_core::Blake3Digest::from_bytes([2; 32]),
                            )
                            .unwrap();
                        port.world.retire_dead_organism(OrganismId(1)).unwrap();
                        assert!(port.world.entity(first).is_none());
                        assert!(port.world.organism_registry().get(OrganismId(1)).is_none());
                    }
                    // A stale renderer row and selected tile remain; neither can authorize care.
                    assert!(app
                        .world()
                        .resource::<LiveBrainPresentationFrameResource>()
                        .current
                        .object(first)
                        .is_some());
                    assert_eq!(care_target(&port.world, pressed_selection), None);
                }
            }
            let selected = app
                .world()
                .resource::<Fvr03ProductionVoxelSelectionResource>()
                .selected;
            let mut state = app.world_mut().resource_mut::<State>();
            state.observe_selection(selected);
            if matches!(change, Change::SelectOther | Change::ClearSelection) {
                assert_eq!(state.evidence, [Evidence::None; 7]);
            }
            let pointer = state.take_pending();
            assert_eq!(
                pointer,
                Some(action),
                "selection changes keep the action, not the old target"
            );
            assert_eq!(state.take_pending(), None);
            let keyboard = app.world().resource::<ButtonInput<KeyCode>>();
            assert!(requested(action, pointer, keyboard, false));
            let result = dispatch_core(&mut port, action, selected);
            if matches!(change, Change::ClearSelection)
                || (action != Action::Food && matches!(change, Change::Die | Change::Retire))
            {
                assert!(result.is_err(), "{action:?}, {change:?}");
                assert!(
                    port.calls.is_empty(),
                    "invalid targets must not reach the runtime port"
                );
            } else {
                let (evidence, call) = match action {
                    Action::Food => {
                        // Food remains a tile-placement command even after the selected body retires.
                        let position = if matches!(change, Change::SelectOther) {
                            Vec3f::new(9.5, 11.5, 0.0)
                        } else {
                            Vec3f::new(4.5, 7.5, 0.0)
                        };
                        (Evidence::Placed(WorldEntityId(41)), Call::Food(position))
                    }
                    Action::Toy => (
                        Evidence::Placed(WorldEntityId(41)),
                        Call::Toy(other_organism),
                    ),
                    Action::Pet | Action::Praise | Action::Scold | Action::Slap => (
                        Evidence::Queued,
                        Call::Care(
                            other_organism,
                            moved,
                            match action {
                                Action::Pet => alife_world::PlayerInteractionV1::Pet,
                                Action::Praise => alife_world::PlayerInteractionV1::Praise,
                                Action::Scold => alife_world::PlayerInteractionV1::Scold,
                                Action::Slap => alife_world::PlayerInteractionV1::Slap,
                                _ => unreachable!(),
                            },
                        ),
                    ),
                    Action::Speech => unreachable!(),
                };
                assert_eq!(result.unwrap(), evidence, "{action:?}, {change:?}");
                assert_eq!(port.calls, vec![call], "{action:?}, {change:?}");
            }
        }
    }
}
#[test]
fn keyboard_food_cancels_planting_before_the_basket_is_dismissed() {
    let mut app = input_app();
    app.insert_resource(creature_grounding::SelectedTerrain(
        alife_world::island_v2_terrain(),
    ));
    app.world_mut().resource_mut::<State>().garden_armed = true;
    app.world_mut()
        .resource_mut::<god_hand::HandInteraction>()
        .held = Some(WorldEntityId(41));
    let key = settings_runtime::bindable_to_keycode(
        Action::Food.binding().default_slot().primary.unwrap(),
    );
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    app.update();
    let dock = app.world().resource::<State>();
    assert!(dock.feed_open && dock.captured);
    assert!(!dock.camera_keys_allowed());
    assert!(!dock.garden_armed);
    assert_eq!(
        app.world().resource::<god_hand::HandInteraction>().held,
        None
    );
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
    app.update();
    let dock = app.world().resource::<State>();
    assert!(!dock.feed_open && dock.captured);
    assert!(dock.camera_keys_allowed());
    assert!(!dock.garden_ground_click);
}

#[test]
fn actual_collect_input_captures_hover_press_wheel_and_release_without_repeat_dispatch() {
    let mut app = input_app();
    app.update();
    let entity = action_entity(app.world_mut(), Action::Pet);
    app.world_mut()
        .entity_mut(entity)
        .insert(Interaction::Hovered);
    app.world_mut()
        .resource_mut::<Messages<MouseWheel>>()
        .write(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: Entity::PLACEHOLDER,
        });
    let before = app.world().resource::<WorldReaderRuns>().0;
    app.update();
    assert!(app.world().resource::<State>().captured);
    assert!(app.world().resource::<State>().camera_keys_allowed());
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
    assert!(app.world().resource::<Messages<MouseWheel>>().is_empty());
    assert_eq!(app.world_mut().resource_mut::<State>().take_pending(), None);
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
    app.world_mut()
        .entity_mut(entity)
        .insert(Interaction::Pressed);
    app.world_mut()
        .resource_mut::<god_hand::HandInteraction>()
        .held = Some(WorldEntityId(41));
    app.update();
    assert_eq!(
        app.world_mut().resource_mut::<State>().take_pending(),
        Some(Action::Pet)
    );
    assert_eq!(
        app.world().resource::<god_hand::HandInteraction>().held,
        None
    );
    app.update();
    assert_eq!(
        app.world_mut().resource_mut::<State>().take_pending(),
        None,
        "held Interaction is not a second action"
    );
    let toy = action_entity(app.world_mut(), Action::Toy);
    app.world_mut().entity_mut(entity).insert(Interaction::None);
    app.world_mut().entity_mut(toy).insert(Interaction::Pressed);
    app.update();
    assert_eq!(
        app.world_mut().resource_mut::<State>().take_pending(),
        None,
        "dragging held click across buttons is not a new action"
    );
    app.world_mut().entity_mut(toy).insert(Interaction::None);
    app.update();
    assert!(app.world().resource::<State>().captured);
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .release(MouseButton::Left);
    app.update();
    assert!(!app.world().resource::<State>().captured);
    assert_eq!(app.world().resource::<WorldReaderRuns>().0, before + 1);
}
#[test]
fn escape_cancels_food_move_and_menu_captures_dismissal_until_all_inputs_release() {
    for paused in [false, true] {
        let mut app = input_app();
        let selected = Some(reference(
            StableVoxelRefKind::Creature,
            Some(WorldEntityId(1)),
        ));
        app.insert_resource(Fvr03ProductionVoxelSelectionResource {
            hovered: selected,
            selected,
        });
        app.world_mut()
            .resource_mut::<Fvr05ProductionUxStateResource>()
            .settings
            .paused = paused;
        app.update();
        let before = app.world().resource::<WorldReaderRuns>().0;
        app.world_mut()
            .resource_mut::<Fvr05ProductionUxStateResource>()
            .pending_food_move = Some(WorldEntityId(41));
        app.world_mut()
            .resource_mut::<god_hand::HandInteraction>()
            .held = Some(WorldEntityId(41));
        for key in [KeyCode::Escape, KeyCode::KeyC, KeyCode::ArrowRight] {
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(key);
        }
        app.world_mut()
            .resource_mut::<Messages<MouseWheel>>()
            .write(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: 1.0,
                window: Entity::PLACEHOLDER,
            });
        app.update();
        assert!(menu::is_open(app.world().resource::<menu::MenuState>()));
        assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
        assert!(app.world().resource::<Messages<MouseWheel>>().is_empty());
        assert_eq!(
            app.world()
                .resource::<Fvr05ProductionUxStateResource>()
                .pending_food_move,
            None
        );
        assert_eq!(
            app.world().resource::<god_hand::HandInteraction>().held,
            None
        );
        assert!(
            app.world()
                .resource::<Fvr05ProductionUxStateResource>()
                .settings
                .paused
        );

        // A dock press while modal never queues care. Keep it and the arrow held
        // across Escape dismissal, including after the pointer leaves the dock.
        let pet = action_entity(app.world_mut(), Action::Pet);
        app.world_mut().entity_mut(pet).insert(Interaction::Pressed);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        {
            let mut keyboard = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keyboard.clear();
            keyboard.release(KeyCode::Escape);
        }
        app.update();
        assert_eq!(app.world_mut().resource_mut::<State>().take_pending(), None);
        assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
        assert!(menu::is_captured(app.world().resource::<menu::MenuState>()));
        assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
        assert_eq!(
            app.world()
                .resource::<Fvr05ProductionUxStateResource>()
                .settings
                .paused,
            paused
        );
        app.world_mut().entity_mut(pet).insert(Interaction::None);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        app.update();
        assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
        assert_eq!(app.world_mut().resource_mut::<State>().take_pending(), None);

        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        app.update();
        assert_eq!(app.world().resource::<WorldReaderRuns>().0, before);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.update();
        assert!(!menu::is_captured(
            app.world().resource::<menu::MenuState>()
        ));
        assert_eq!(app.world().resource::<WorldReaderRuns>().0, before + 1);
        assert_eq!(
            app.world()
                .resource::<Fvr03ProductionVoxelSelectionResource>()
                .selected,
            selected
        );

        app.world_mut().entity_mut(pet).insert(Interaction::Pressed);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        assert_eq!(
            app.world_mut().resource_mut::<State>().take_pending(),
            Some(Action::Pet),
            "a fresh deliberate press works after complete release"
        );
    }
}
#[cfg(not(feature = "gpu-runtime"))]
fn composer_fixtures() -> Vec<Value> {
    vec![]
}

#[test]
fn unavailable_frontend_dispatch_never_invents_completion_or_biological_success() {
    let mut ui = ux();
    #[cfg(feature = "gpu-runtime")]
    let mut frame =
        LiveBrainPresentationFrameResource::from_authoritative_world(&authoritative_world())
            .unwrap();
    for action in ACTIONS {
        let evidence = dispatch(
            action,
            Some(reference(
                StableVoxelRefKind::Creature,
                Some(WorldEntityId(1)),
            )),
            &mut ui,
            #[cfg(feature = "gpu-runtime")]
            None,
            #[cfg(feature = "gpu-runtime")]
            &mut frame,
        );
        assert_eq!(evidence, Evidence::Unavailable);
        assert!(ui
            .last_error
            .as_deref()
            .unwrap()
            .contains("GPU runtime unavailable"));
        assert!(ui.last_action.ends_with("unavailable"));
    }
}

#[test]
fn selected_ball_reuses_the_toy_control_without_reoffering_to_the_followed_resident() {
    let mut port = TestPort::new();
    let ball = port
        .world
        .spawn_toy("rattle", Vec3f::new(8., 0., 0.), true)
        .unwrap();
    let station = port
        .world
        .spawn_toy("player-activity-toy", Vec3f::new(8., 0., 3.), false)
        .unwrap();
    let selected = Some(reference(StableVoxelRefKind::Resource, Some(ball)));
    let followed = port.world.entity_id("agent");
    let target = contextual_target(Action::Toy, selected, None, followed, &port.world);
    assert_eq!(target, selected);
    assert_eq!(
        dispatch_core(&mut port, Action::Toy, target).unwrap(),
        Evidence::Rolled(ball)
    );
    assert!(port.calls.is_empty());
    for _ in 0..60 {
        port.world.try_advance_tick().unwrap();
    }
    assert_eq!(port.world.last_chime_strike().map(|x| x.1), Some(station));
    port.world.begin_player_hold(ball).unwrap();
    assert_eq!(
        contextual_target(Action::Toy, selected, None, followed, &port.world),
        selected
    );
    assert!(dispatch_core(&mut port, Action::Toy, selected).is_err());
    assert!(port.calls.is_empty());
}
