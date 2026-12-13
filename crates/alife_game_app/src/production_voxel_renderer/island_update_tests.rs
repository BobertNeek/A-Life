//! CPU/ECS checks for island output changes, without renderer or GPU plugins.
use super::*;
use bevy::{ecs::change_detection::Tick, gltf::GltfPrimitive};
use std::time::Duration;

#[derive(Resource, Default, Debug, PartialEq, Eq)]
struct ChangedOutputs {
    visibility: usize,
    lights: usize,
    cascades: usize,
    meshes: usize,
    terrain_lods: usize,
    prop_ranges: usize,
}

fn record_changes(
    visibility: Query<(), (With<PropRange>, Changed<Visibility>)>,
    lights: Query<(), (With<TerrainSun>, Changed<DirectionalLight>)>,
    cascades: Query<(), (With<TerrainSun>, Changed<bevy::light::CascadeShadowConfig>)>,
    meshes: Query<(), Changed<Mesh3d>>,
    terrain_lods: Query<(), Changed<TerrainLod>>,
    prop_ranges: Query<(), Changed<PropRange>>,
    mut changed: ResMut<ChangedOutputs>,
) {
    *changed = ChangedOutputs {
        visibility: visibility.iter().count(),
        lights: lights.iter().count(),
        cascades: cascades.iter().count(),
        meshes: meshes.iter().count(),
        terrain_lods: terrain_lods.iter().count(),
        prop_ranges: prop_ranges.iter().count(),
    };
}

fn flat_surface() -> alife_world::TerrainSurface {
    alife_world::TerrainSurface::from_data(alife_world::TerrainData {
        width: 2,
        depth: 2,
        origin_x: 0.0,
        origin_z: 0.0,
        spacing: 1.0,
        heights: vec![0.0; 4],
        obstacles: vec![],
        water_level: None,
    })
    .unwrap()
}

fn fixture() -> (App, Entity) {
    let mut app = App::new();
    app.insert_resource(Time::<()>::default())
        .init_resource::<Assets<Gltf>>()
        .init_resource::<Assets<GltfMesh>>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<ChangedOutputs>()
        .insert_resource(IslandAssets {
            terrain: Handle::default(),
            props: BTreeMap::new(),
            v2: false,
            surface: std::sync::Arc::new(flat_surface()),
            spawned: true,
            bootstrap_ground: None,
            follow_focus: None,
            last_eye: Vec2::ZERO,
            next_update: 0.0,
            terrain_roughness: Vec::new(),
            terrain_textures: Vec::new(),
            wet: false,
        })
        .add_systems(Update, (update, record_changes).chain());
    let camera = app
        .world_mut()
        .spawn((
            Fvr03ProductionVoxelCamera {
                mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
            },
            Transform::from_translation(Vec3::new(0.5, 300.0, 0.5))
                .looking_at(Vec3::new(0.5, 0.0, 0.5), Vec3::Z),
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: bevy::camera::ScalingMode::FixedVertical {
                    viewport_height: 30.0,
                },
                ..OrthographicProjection::default_3d()
            }),
        ))
        .id();
    (app, camera)
}

fn advance(app: &mut App, millis: u64) {
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(Duration::from_millis(millis));
    app.update();
}

#[test]
fn a_camera_cut_refreshes_the_destination_before_the_next_timed_update() {
    let (mut app, camera) = fixture();
    app.world_mut().resource_mut::<IslandAssets>().v2 = true;
    let here = spawn_prop(&mut app, Vec3::new(0.5, 0., 0.5), false, 45.);
    let there = spawn_prop(&mut app, Vec3::new(200.5, 0., 0.5), false, 45.);
    app.update();
    assert_eq!(
        app.world().get::<Visibility>(here),
        Some(&Visibility::Inherited)
    );
    assert_eq!(
        app.world().get::<Visibility>(there),
        Some(&Visibility::Hidden)
    );
    app.world_mut()
        .get_mut::<Transform>(camera)
        .unwrap()
        .translation
        .x += 200.;
    advance(&mut app, 16);
    assert_eq!(
        app.world().get::<Visibility>(here),
        Some(&Visibility::Hidden)
    );
    assert_eq!(
        app.world().get::<Visibility>(there),
        Some(&Visibility::Inherited)
    );
}

#[test]
fn free_field_view_keeps_near_trees_and_shadows_when_looking_past_the_horizon() {
    let (mut app, camera) = fixture();
    app.world_mut().resource_mut::<IslandAssets>().v2 = true;
    let tree = spawn_prop(&mut app, Vec3::new(0.5, 0., 0.5), true, 158.);
    let sun = spawn_sun(&mut app, true, 3);
    for pitch in [-0.001, 0., 0.4] {
        let pose = Transform::from_xyz(0.5, 3., 9.).looking_to(Vec3::new(0., pitch, -1.), Vec3::Y);
        app.world_mut()
            .entity_mut(camera)
            .insert((pose, Projection::Perspective(default())));
        advance(&mut app, 201);
        let world = app.world();
        assert_eq!(world.get::<Visibility>(tree), Some(&Visibility::Inherited));
        assert_eq!(world.get::<PropRange>(tree).unwrap().current, 0);
        let shadows = world.get::<bevy::light::CascadeShadowConfig>(sun).unwrap();
        assert_eq!(shadows.bounds, [14., 40., 104.]);
    }
}

#[test]
fn detail_focus_preserves_near_hits_and_distant_orthographic_origins() {
    let terrain = flat_surface();
    let target = Vec3::new(0.5, 0., 0.5);
    for (eye, projection) in [
        (Vec3::new(0.5, 2., 6.), Projection::Perspective(default())),
        (
            Vec3::new(0.5, 125., 186.),
            Projection::Perspective(default()),
        ),
        (
            Vec3::new(0.5, 90., 450.),
            Projection::Orthographic(OrthographicProjection::default_3d()),
        ),
    ] {
        let camera = Transform::from_translation(eye).looking_at(target, Vec3::Y);
        assert!(island_detail_focus(&camera, &projection, &terrain).distance(target) < 0.01);
    }
}

#[test]
fn grazing_follow_keeps_nearby_props_and_releases_focus_when_target_is_lost() {
    let (mut app, camera) = fixture();
    let pose = Transform::from_xyz(0.5, 1., 2.5).looking_to(Vec3::new(0., -0.02, -1.), Vec3::Y);
    app.world_mut()
        .entity_mut(camera)
        .insert((pose, Projection::Perspective(default())));
    let body = Vec3::new(0.5, 0., 0.5);
    let prop = spawn_prop(&mut app, body, false, 8.);
    let creature = app
        .world_mut()
        .spawn((
            Transform::from_translation(body),
            ProductionCreatureAssemblyRoot {
                stable_id: WorldEntityId(11),
                organism_id: OrganismId(1),
                display_only: true,
            },
        ))
        .id();
    app.insert_resource(Fvr04ProductionCreatureFollowResource {
        enabled: true,
        target_stable_id: Some(WorldEntityId(11)),
    });
    app.update();
    let island = app.world().resource::<IslandAssets>();
    assert!(focus_on_surface(&pose, &island.surface).distance(body) > 40.);
    let perspective = Projection::Perspective(default());
    assert_eq!(island.detail_focus(&pose, &perspective), body);
    assert_eq!(
        app.world().get::<Visibility>(prop),
        Some(&Visibility::Inherited)
    );

    // A display frame between terrain refreshes still feeds the ground cover.
    let moved = body + Vec3::X * 0.1;
    app.world_mut()
        .get_mut::<Transform>(creature)
        .unwrap()
        .translation = moved;
    advance(&mut app, 16);
    assert_eq!(
        app.world()
            .resource::<IslandAssets>()
            .detail_focus(&pose, &perspective),
        moved
    );
    app.world_mut()
        .resource_mut::<Fvr04ProductionCreatureFollowResource>()
        .enabled = false;
    advance(&mut app, 16);
    assert_eq!(app.world().resource::<IslandAssets>().follow_focus, None);
    app.world_mut()
        .resource_mut::<Fvr04ProductionCreatureFollowResource>()
        .enabled = true;
    advance(&mut app, 16);
    assert_eq!(
        app.world().resource::<IslandAssets>().follow_focus,
        Some(moved)
    );
    app.world_mut().despawn(creature);
    advance(&mut app, 201);
    assert_eq!(app.world().resource::<IslandAssets>().follow_focus, None);
    assert_eq!(
        app.world().get::<Visibility>(prop),
        Some(&Visibility::Hidden)
    );
}

fn levels(app: &App) -> [Handle<Mesh>; 3] {
    std::array::from_fn(|_| app.world().resource::<Assets<Mesh>>().reserve_handle())
}

fn spawn_prop(app: &mut App, position: Vec3, tree: bool, distance: f32) -> Entity {
    let meshes = levels(app);
    app.world_mut()
        .spawn((
            Mesh3d(meshes[0].clone()),
            Visibility::Hidden,
            PropRange {
                position,
                distance,
                meshes,
                current: 0,
                tree,
            },
        ))
        .id()
}

fn spawn_sun(app: &mut App, enabled: bool, count: usize) -> Entity {
    app.world_mut()
        .spawn((
            DirectionalLight {
                shadows_enabled: enabled,
                ..default()
            },
            bevy::light::CascadeShadowConfig::default(),
            TerrainSun {
                enabled,
                cascades: count,
            },
        ))
        .id()
}

fn set_height(app: &mut App, camera: Entity, height: f32) {
    let mut projection = app.world_mut().get_mut::<Projection>(camera).unwrap();
    let Projection::Orthographic(projection) = &mut *projection else {
        panic!("orthographic fixture");
    };
    projection.scaling_mode = bevy::camera::ScalingMode::FixedVertical {
        viewport_height: height,
    };
}

fn changed_tick<T: Component>(app: &App, entity: Entity) -> Tick {
    app.world()
        .entity(entity)
        .get_ref::<T>()
        .unwrap()
        .last_changed()
}

fn assert_quiet(app: &App) {
    assert_eq!(
        app.world().resource::<ChangedOutputs>(),
        &ChangedOutputs::default()
    );
}

#[test]
fn zoom_threshold_throttle_and_lod_transitions_are_preserved() {
    let (mut app, camera) = fixture();
    let small = spawn_prop(&mut app, Vec3::new(0.5, 0.0, 0.5), false, 45.0);
    let tree = spawn_prop(&mut app, Vec3::new(0.5, 0.0, 0.5), true, 360.0);
    let sun = spawn_sun(&mut app, true, 3);
    app.update();
    set_height(&mut app, camera, 240.0);
    advance(&mut app, 100);
    assert_quiet(&app);
    assert_eq!(
        *app.world().get::<Visibility>(small).unwrap(),
        Visibility::Inherited
    );
    advance(&mut app, 101);
    assert_eq!(
        *app.world().get::<Visibility>(small).unwrap(),
        Visibility::Hidden
    );
    assert_eq!(
        *app.world().get::<Visibility>(tree).unwrap(),
        Visibility::Inherited
    );
    assert_eq!(app.world().get::<PropRange>(small).unwrap().current, 1);
    assert!(
        !app.world()
            .get::<DirectionalLight>(sun)
            .unwrap()
            .shadows_enabled
    );
    let disabled_config_tick = changed_tick::<bevy::light::CascadeShadowConfig>(&app, sun);
    advance(&mut app, 201);
    assert_quiet(&app);
    assert_eq!(
        changed_tick::<bevy::light::CascadeShadowConfig>(&app, sun),
        disabled_config_tick
    );
    set_height(&mut app, camera, 351.0);
    advance(&mut app, 201);
    assert_eq!(app.world().get::<PropRange>(tree).unwrap().current, 2);
    set_height(&mut app, camera, 30.0);
    advance(&mut app, 201);
    assert_eq!(
        *app.world().get::<Visibility>(small).unwrap(),
        Visibility::Inherited
    );
    assert_eq!(app.world().get::<PropRange>(tree).unwrap().current, 0);
    assert!(
        app.world()
            .get::<DirectionalLight>(sun)
            .unwrap()
            .shadows_enabled
    );
    advance(&mut app, 201);
    assert_quiet(&app);
}

#[test]
fn stationary_camera_still_tracks_creature_occupancy_and_removal() {
    let (mut app, _) = fixture();
    let meshes = levels(&app);
    app.init_resource::<Assets<StandardMaterial>>();
    let materials: [Handle<StandardMaterial>; 3] = std::array::from_fn(|_| {
        app.world()
            .resource::<Assets<StandardMaterial>>()
            .reserve_handle()
    });
    let near_material = materials[0].clone();
    let far_material = materials[2].clone();
    let center = Vec3::new(500.0, 0.0, 0.5);
    let chunk = app
        .world_mut()
        .spawn((
            Mesh3d(meshes[0].clone()),
            MeshMaterial3d(near_material.clone()),
            TerrainLod {
                meshes,
                materials,
                center,
                current: 0,
            },
        ))
        .id();
    app.update();
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 2);
    assert_eq!(
        app.world()
            .get::<MeshMaterial3d<StandardMaterial>>(chunk)
            .unwrap()
            .0,
        far_material
    );
    let creature = app
        .world_mut()
        .spawn((
            Transform::from_translation(center),
            ProductionCreatureAssemblyRoot {
                stable_id: WorldEntityId(1),
                organism_id: OrganismId(1),
                display_only: true,
            },
        ))
        .id();
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 0);
    assert_eq!(
        app.world()
            .get::<MeshMaterial3d<StandardMaterial>>(chunk)
            .unwrap()
            .0,
        near_material
    );
    app.world_mut()
        .get_mut::<Transform>(creature)
        .unwrap()
        .translation
        .x += 100.0;
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 2);
    app.world_mut()
        .get_mut::<Transform>(creature)
        .unwrap()
        .translation = center;
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 0);
    app.world_mut().despawn(creature);
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 2);
    advance(&mut app, 201);
    assert_quiet(&app);
}

fn install_spawn_assets(app: &mut App) {
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<GltfMesh>>()
        .add(GltfMesh {
            index: 0,
            name: "fixture".into(),
            primitives: vec![GltfPrimitive {
                index: 0,
                parent_mesh_index: 0,
                name: "fixture".into(),
                mesh: Handle::default(),
                material: Some(Handle::default()),
                extras: None,
                material_extras: None,
            }],
            extras: None,
        });
    let mut named_meshes = bevy::platform::collections::HashMap::default();
    for level in 0..3 {
        named_meshes.insert(
            format!("Island_0_0_L{level}").into_boxed_str(),
            mesh.clone(),
        );
        for prop in placements() {
            named_meshes.insert(
                format!("{}_L{level}", prop.kind).into_boxed_str(),
                mesh.clone(),
            );
        }
    }
    let gltf = app.world_mut().resource_mut::<Assets<Gltf>>().add(Gltf {
        scenes: vec![],
        named_scenes: default(),
        meshes: vec![],
        named_meshes,
        materials: vec![],
        named_materials: default(),
        nodes: vec![],
        named_nodes: default(),
        skins: vec![],
        named_skins: default(),
        default_scene: None,
        animations: vec![],
        named_animations: default(),
        source: None,
    });
    let mut assets = app.world_mut().resource_mut::<IslandAssets>();
    assets.terrain = gltf.clone();
    assets.props = placements()
        .iter()
        .map(|p| (p.kind.clone(), gltf.clone()))
        .collect();
    assets.spawned = false;
}

#[test]
fn deferred_initial_population_is_reconciled_then_stops_visibility_writes() {
    let (mut app, camera) = fixture();
    install_spawn_assets(&mut app);
    app.update();
    assert!(app.world().resource::<IslandAssets>().spawned);
    let world = app.world_mut();
    let mut props = world.query::<(&PropRange, &Visibility)>();
    assert_eq!(props.iter(world).count(), 3716);
    assert!(props
        .iter(world)
        .all(|(_, visibility)| *visibility == Visibility::Hidden));
    advance(&mut app, 201);
    let world = app.world_mut();
    let camera = world.get::<Transform>(camera).unwrap();
    let focus = focus_on_surface(camera, &world.resource::<IslandAssets>().surface);
    let mut props = world.query::<(&PropRange, &Visibility)>();
    let mut visible = 0;
    for (prop, visibility) in props.iter(world) {
        let distance = Vec2::new(prop.position.x - focus.x, prop.position.z - focus.z).length();
        let (expected_visibility, expected_lod) =
            prop_view_state(prop.tree, prop.distance, distance, 30.0);
        assert_eq!(*visibility, expected_visibility);
        assert_eq!(prop.current, expected_lod);
        visible += usize::from(*visibility == Visibility::Inherited);
    }
    assert!(visible > 0);
    advance(&mut app, 201);
    assert_quiet(&app);
}
