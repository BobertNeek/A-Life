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

pub(in crate::production_voxel_renderer) fn ux() -> PlayState {
    let profile = FrontendProfileId::MinimumSettings30x30;
    PlayState {
        settings: PlaySettings {
            schema: "alife.fvr05.production_ux.v1".into(),
            schema_version: 1,
            selected_profile: profile,
            preferred_profile_for_next_launch: profile,
            camera_mode: "orbit".into(),
            paused: false,
            run_mode: None,
            simulation_speed: 1.0,
            follow_selection: false,
            show_menu: false,
            show_settings: false,
            pause_on_focus_loss: true,
            preferences: Default::default(),
            selected_stable_id: None,
            source_save_path: String::new(),
            runtime_save_path: String::new(),
            created_world_save_path: String::new(),
            asset_manifest_path: String::new(),
            backend_descriptor: "UI-only fixture".into(),
            validation_receipt: String::new(),
            speech_word_bindings_by_save: Default::default(),
        },
        animation_speed: 0.0,
        debug_mode: false,
        show_help: false,
        ui_settings_path: PathBuf::new(),
        source_save_path: PathBuf::new(),
        asset_root: PathBuf::new(),
        shared_asset_root: PathBuf::new(),
        profile_id: profile,
        population: 0,
        save_id: "UI-only fixture".into(),
        deterministic_seed: 21,
        gpu_runtime_state: None,
        last_action: String::new(),
        last_error: None,
        profile_recovery_pending: false,
        menu_saved_pause: None,
        focus_suspended: false,
        pending_food_move: None,
        last_manual_checkpoint_status: None,
        manual_save_rejected: false,
    }
}

pub(crate) fn layout_app(size: Vec2) -> App {
    let mut app = App::new();
    app.add_plugins((
        HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
        HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
    ))
    .init_resource::<UiScale>()
    .init_resource::<UiSurface>()
    .init_resource::<bevy::text::TextPipeline>()
    .init_resource::<bevy::text::FontCx>()
    .init_resource::<bevy::text::RemSize>()
    .add_systems(PostUpdate, (ApplyDeferred, propagate_ui_target_cameras, ui_layout_system).chain())
    .configure_sets(
        PostUpdate,
        PropagateSet::<ComputedUiTargetCamera>::default().after(propagate_ui_target_cameras).before(ui_layout_system),
    )
    .configure_sets(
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
    app.insert_resource(ux()).insert_resource(VoxelSelection { hovered: None, selected: None });
    spawn(app.world_mut());
    sync(app.world_mut());
    app
}

struct TestPort {
    world: HeadlessWorld,
    reject: bool,
}
impl TestPort {
    fn res(&self) -> Result<WorldEntityId, GameAppShellError> {
        if self.reject {
            Err(GameAppShellError::frontend("world declined fixture"))
        } else {
            Ok(WorldEntityId(41))
        }
    }
}
impl CarePort for TestPort {
    fn world(&self) -> &HeadlessWorld {
        &self.world
    }
    fn food(&mut self, _: Vec3f) -> Result<WorldEntityId, GameAppShellError> {
        self.res()
    }
    fn toy(&mut self, _: OrganismId) -> Result<WorldEntityId, GameAppShellError> {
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
        .init_resource::<WorldReaderRuns>()
        .insert_resource(PresentationFrames::from_authoritative_world(&authoritative_world()).unwrap());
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
    let mut port = TestPort { world: authoritative_world(), reject: false };
    let stable = port.world.entity_id("agent").unwrap();
    let selected = Some(reference(StableVoxelRefKind::Creature, Some(stable)));
    let moved = Vec3f::new(1.25, 2.5, 0.0);
    port.world.editor_move_object(stable, moved).unwrap();
    assert_eq!(
        (care_target(&port.world, selected), care_target(&port.world, None)),
        (Some((OrganismId(1), moved)), None)
    );

    for (action, expected) in [
        (Action::Food, Evidence::Placed(WorldEntityId(41))),
        (Action::Pet, Evidence::Queued),
        (Action::Toy, Evidence::Placed(WorldEntityId(41))),
        (Action::Praise, Evidence::Queued),
        (Action::Scold, Evidence::Queued),
        (Action::Slap, Evidence::Queued),
    ] {
        assert_eq!(dispatch_core_with_feed_and_source(&mut port, action, selected, None, None).unwrap(), expected);
        port.reject = true;
        assert!(dispatch_core_with_feed_and_source(&mut port, action, selected, None, None).is_err());
        port.reject = false;
    }
    assert!(dispatch_core_with_feed_and_source(&mut port, Action::Speech, selected, None, None).is_err());

    let mut dead = port.world.organism_registry().get(OrganismId(1)).unwrap().clone();
    dead.mark_dead(Tick::ZERO).unwrap();
    port.world.replace_organism_record_exact(dead).unwrap();
    assert_eq!(care_target(&port.world, selected), None);
    assert!(dispatch_core_with_feed_and_source(&mut port, Action::Pet, selected, None, None).is_err());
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
    assert_eq!(
        (
            app.world().resource::<WorldReaderRuns>().0,
            hover(app.world()),
            app.world().resource::<god_hand::HandInteraction>().ground
        ),
        (before, None, floor)
    );

    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    app.world_mut().entity_mut(entity).insert(UiPointer::Pressed);
    app.world_mut().resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(41));
    app.update();
    assert_eq!(
        (
            app.world_mut().resource_mut::<State>().take_pending(),
            app.world().resource::<god_hand::HandInteraction>().held
        ),
        (Some(Action::Pet), None)
    );

    let toy = action_entity(app.world_mut(), Action::Toy);
    app.world_mut().entity_mut(entity).insert(UiPointer::None);
    app.world_mut().entity_mut(toy).insert(UiPointer::Pressed);
    app.update();
    assert_eq!(app.world_mut().resource_mut::<State>().take_pending(), None);

    app.world_mut().entity_mut(toy).insert(UiPointer::None);
    app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
    app.update();
    assert!(!app.world().resource::<State>().captured && app.world().resource::<WorldReaderRuns>().0 == before + 1);
}

#[test]
fn desktop_shortcuts_escape_layering_and_food_basket_selection() {
    let mut app = input_app();
    app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    let keys = |app: &mut App, press: &[KeyCode]| {
        let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        kb.reset_all();
        for &key in press {
            kb.press(key);
        }
    };
    for key in [KeyCode::KeyE, KeyCode::KeyX, KeyCode::KeyM, KeyCode::KeyL, KeyCode::F6] {
        keys(&mut app, &[KeyCode::ControlLeft, key]);
        app.update();
        let dock = app.world().resource::<State>();
        assert!(!dock.feed_open && !dock.drawer.open && !menu::is_open(app.world().resource::<menu::MenuState>()));
    }
    app.world_mut().resource_mut::<PlayState>().show_help = true;
    keys(&mut app, &[KeyCode::KeyE]);
    app.update();
    assert!(app.world().resource::<State>().feed_open);
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(
        !app.world().resource::<State>().feed_open
            && app.world().resource::<PlayState>().show_help
            && !menu::is_open(app.world().resource::<menu::MenuState>())
    );
    app.world_mut().resource_mut::<State>().garden_armed = true;
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(!app.world().resource::<State>().garden_armed && app.world().resource::<PlayState>().show_help);
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(
        !app.world().resource::<PlayState>().show_help && !menu::is_open(app.world().resource::<menu::MenuState>())
    );
    keys(&mut app, &[KeyCode::Escape]);
    app.update();
    assert!(menu::is_open(app.world().resource::<menu::MenuState>()));

    for (presses, expected) in [(vec![KeyCode::Enter], 1), (vec![KeyCode::ArrowRight, KeyCode::Enter], 2), (vec![], 1)]
    {
        let mut app = input_app();
        app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
        let w = app.world_mut();
        let button = w
            .query::<(Entity, &FeedChoice, &AccessibilityNode)>()
            .iter(w)
            .find_map(|(entity, choice, label)| {
                let (name, _, detail) = BASKET[choice.0];
                assert_eq!((label.label(), label.description()), (Some(name), Some(detail)));
                (choice.0 == 1).then_some(entity)
            })
            .unwrap();
        w.resource_mut::<State>().feed_open = true;
        w.entity_mut(button).insert(UiPointer::Hovered);
        collect_input(w);
        assert_eq!(w.resource::<State>().feed_focus, 1);
        if presses.is_empty() {
            w.entity_mut(button).insert(UiPointer::Pressed);
            w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        } else {
            for key in presses {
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
fn basket_ring_follows_tile_centers_on_terrain_reuses_assets_and_clears() {
    use bevy::camera::primitives::Aabb;
    use bevy::mesh::VertexAttributeValues;
    let mut w = World::new();
    w.init_resource::<Assets<Mesh>>();
    w.init_resource::<Assets<StandardMaterial>>();
    let terrain = alife_world::island_v2_terrain();
    let mut surface = creature_grounding::RenderedTerrainSurface::from_meshes(std::iter::empty(), 1.);
    surface.set_surface(Some(terrain.surface().clone()));
    w.insert_resource(surface);
    island_feedback::sync_basket(&mut w, Some(VoxelTileCoord::new(4, 7)));
    let (entity, mesh) = w.query::<(Entity, &Mesh3d)>().single(&w).unwrap();
    let handle = mesh.0.clone();
    let pick = w.get::<bevy::picking::Pickable>(entity).unwrap();
    assert!(!pick.should_block_lower && !pick.is_hoverable);
    w.entity_mut(entity).insert(Aabb::from_min_max(Vec3::ZERO, Vec3::ONE));
    for x in [4, 9] {
        island_feedback::sync_basket(&mut w, Some(VoxelTileCoord::new(x, 7)));
        assert_eq!(
            (w.get::<Mesh3d>(entity).unwrap().0.clone(), w.get::<Aabb>(entity).is_some()),
            (handle.clone(), x == 4)
        );
        let Some(VertexAttributeValues::Float32x3(pts)) =
            w.resource::<Assets<Mesh>>().get(&handle).unwrap().attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!()
        };
        let (p, q) = (Vec3::from_array(pts[0]), Vec3::from_array(pts[pts.len() / 2 - 1]));
        assert!(((p + q) * 0.5).xz().distance(Vec2::new(x as f32 + 0.5, 7.5)) < 0.001);
        assert!((p.y - terrain.surface().height(p.x, p.z).unwrap() - 0.055).abs() < 0.001);
        assert_eq!((w.resource::<Assets<Mesh>>().len(), w.resource::<Assets<StandardMaterial>>().len()), (1, 1));
    }
    island_feedback::sync_basket(&mut w, None);
    assert!(w.get::<Mesh3d>(entity).is_none());
}
