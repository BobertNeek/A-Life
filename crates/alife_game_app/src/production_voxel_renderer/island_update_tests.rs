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
    vis: Query<(), (With<PropRange>, Changed<Visibility>)>,
    lights: Query<(), (With<TerrainSun>, Changed<DirectionalLight>)>,
    cascades: Query<(), (With<TerrainSun>, Changed<bevy::light::CascadeShadowConfig>)>,
    meshes: Query<(), Changed<Mesh3d>>,
    lods: Query<(), Changed<TerrainLod>>,
    ranges: Query<(), Changed<PropRange>>,
    mut out: ResMut<ChangedOutputs>,
) {
    *out = ChangedOutputs {
        visibility: vis.iter().count(),
        lights: lights.iter().count(),
        cascades: cascades.iter().count(),
        meshes: meshes.iter().count(),
        terrain_lods: lods.iter().count(),
        prop_ranges: ranges.iter().count(),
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
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric },
            Transform::from_translation(Vec3::new(0.5, 300.0, 0.5)).looking_at(Vec3::new(0.5, 0.0, 0.5), Vec3::Z),
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::FixedVertical { viewport_height: 30.0 },
                ..OrthographicProjection::default_3d()
            }),
        ))
        .id();
    (app, camera)
}

fn advance(app: &mut App, ms: u64) {
    app.world_mut().resource_mut::<Time>().advance_by(Duration::from_millis(ms));
    app.update();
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
            PropRange { position, distance, meshes, current: 0, tree },
        ))
        .id()
}
fn spawn_sun(app: &mut App, enabled: bool, cascades: usize) -> Entity {
    app.world_mut()
        .spawn((
            DirectionalLight { shadow_maps_enabled: enabled, ..default() },
            bevy::light::CascadeShadowConfig::default(),
            TerrainSun { enabled, cascades },
        ))
        .id()
}
fn set_height(app: &mut App, cam: Entity, h: f32) {
    let Projection::Orthographic(p) = &mut *app.world_mut().get_mut::<Projection>(cam).unwrap() else { panic!() };
    p.scaling_mode = ScalingMode::FixedVertical { viewport_height: h };
}
fn changed_tick<T: Component>(app: &App, e: Entity) -> Tick {
    app.world().entity(e).get_ref::<T>().unwrap().last_changed()
}
fn assert_quiet(app: &App) {
    assert_eq!(app.world().resource::<ChangedOutputs>(), &ChangedOutputs::default());
}

#[test]
fn camera_cuts_horizon_views_and_detail_focus_keep_near_detail() {
    let (mut app, cam) = fixture();
    app.world_mut().resource_mut::<IslandAssets>().v2 = true;
    let here = spawn_prop(&mut app, Vec3::new(0.5, 0., 0.5), false, 45.);
    let there = spawn_prop(&mut app, Vec3::new(200.5, 0., 0.5), false, 45.);
    app.update();
    assert_eq!(
        (app.world().get::<Visibility>(here), app.world().get::<Visibility>(there)),
        (Some(&Visibility::Inherited), Some(&Visibility::Hidden))
    );
    app.world_mut().get_mut::<Transform>(cam).unwrap().translation.x += 200.;
    advance(&mut app, 16);
    assert_eq!(
        (app.world().get::<Visibility>(here), app.world().get::<Visibility>(there)),
        (Some(&Visibility::Hidden), Some(&Visibility::Inherited))
    );

    let tree = spawn_prop(&mut app, Vec3::new(0.5, 0., 0.5), true, 158.);
    let sun = spawn_sun(&mut app, true, 3);
    for pitch in [-0.001, 0., 0.4] {
        let pose = Transform::from_xyz(0.5, 3., 9.).looking_to(Vec3::new(0., pitch, -1.), Vec3::Y);
        app.world_mut().entity_mut(cam).insert((pose, Projection::Perspective(default())));
        advance(&mut app, 201);
        assert_eq!(app.world().get::<Visibility>(tree), Some(&Visibility::Inherited));
        assert_eq!(app.world().get::<PropRange>(tree).unwrap().current, 0);
        assert_eq!(app.world().get::<bevy::light::CascadeShadowConfig>(sun).unwrap().bounds, [14., 40., 104.]);
    }

    let terrain = flat_surface();
    let target = Vec3::new(0.5, 0., 0.5);
    for (eye, proj) in [
        (Vec3::new(0.5, 2., 6.), Projection::Perspective(default())),
        (Vec3::new(0.5, 125., 186.), Projection::Perspective(default())),
        (Vec3::new(0.5, 90., 450.), Projection::Orthographic(OrthographicProjection::default_3d())),
    ] {
        assert!(
            island_detail_focus(&Transform::from_translation(eye).looking_at(target, Vec3::Y), &proj, &terrain)
                .distance(target)
                < 0.01
        );
    }
}

#[test]
fn grazing_follow_and_creature_occupancy_track_target_lifecycle() {
    let (mut app, cam) = fixture();
    let pose = Transform::from_xyz(0.5, 1., 2.5).looking_to(Vec3::new(0., -0.02, -1.), Vec3::Y);
    app.world_mut().entity_mut(cam).insert((pose, Projection::Perspective(default())));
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
    let persp = Projection::Perspective(default());
    assert!(focus_on_surface(&pose, &app.world().resource::<IslandAssets>().surface).distance(body) > 40.);
    assert_eq!(app.world().resource::<IslandAssets>().detail_focus(&pose, &persp), body);
    assert_eq!(app.world().get::<Visibility>(prop), Some(&Visibility::Inherited));

    let moved = body + Vec3::X * 0.1;
    app.world_mut().get_mut::<Transform>(creature).unwrap().translation = moved;
    advance(&mut app, 16);
    assert_eq!(app.world().resource::<IslandAssets>().detail_focus(&pose, &persp), moved);
    app.world_mut().resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
    advance(&mut app, 16);
    assert_eq!(app.world().resource::<IslandAssets>().follow_focus, None);
    app.world_mut().resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = true;
    advance(&mut app, 16);
    assert_eq!(app.world().resource::<IslandAssets>().follow_focus, Some(moved));
    app.world_mut().despawn(creature);
    advance(&mut app, 201);
    assert_eq!(
        (app.world().resource::<IslandAssets>().follow_focus, app.world().get::<Visibility>(prop)),
        (None, Some(&Visibility::Hidden))
    );

    let (mut app, _) = fixture();
    let meshes = levels(&app);
    app.init_resource::<Assets<StandardMaterial>>();
    let mats: [Handle<StandardMaterial>; 3] =
        std::array::from_fn(|_| app.world().resource::<Assets<StandardMaterial>>().reserve_handle());
    let (near_m, far_m, center) = (mats[0].clone(), mats[2].clone(), Vec3::new(500.0, 0.0, 0.5));
    let chunk = app
        .world_mut()
        .spawn((
            Mesh3d(meshes[0].clone()),
            MeshMaterial3d(near_m.clone()),
            TerrainLod { meshes, materials: mats, center, current: 0 },
        ))
        .id();
    app.update();
    assert_eq!(
        (
            app.world().get::<TerrainLod>(chunk).unwrap().current,
            app.world().get::<MeshMaterial3d<StandardMaterial>>(chunk).unwrap().0.clone()
        ),
        (2, far_m)
    );
    let c = app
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
    assert_eq!(
        (
            app.world().get::<TerrainLod>(chunk).unwrap().current,
            app.world().get::<MeshMaterial3d<StandardMaterial>>(chunk).unwrap().0.clone()
        ),
        (0, near_m)
    );
    app.world_mut().get_mut::<Transform>(c).unwrap().translation.x += 100.0;
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 2);
    app.world_mut().get_mut::<Transform>(c).unwrap().translation = center;
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 0);
    app.world_mut().despawn(c);
    advance(&mut app, 201);
    assert_eq!(app.world().get::<TerrainLod>(chunk).unwrap().current, 2);
    advance(&mut app, 201);
    assert_quiet(&app);
}

#[test]
fn deferred_population_zoom_thresholds_and_throttle_stay_quiet() {
    let (mut app, cam) = fixture();
    let small = spawn_prop(&mut app, Vec3::new(0.5, 0.0, 0.5), false, 45.0);
    let tree = spawn_prop(&mut app, Vec3::new(0.5, 0.0, 0.5), true, 360.0);
    let sun = spawn_sun(&mut app, true, 3);
    app.update();
    set_height(&mut app, cam, 240.0);
    advance(&mut app, 100);
    assert_quiet(&app);
    assert_eq!(*app.world().get::<Visibility>(small).unwrap(), Visibility::Inherited);
    advance(&mut app, 101);
    assert_eq!(
        (
            *app.world().get::<Visibility>(small).unwrap(),
            *app.world().get::<Visibility>(tree).unwrap(),
            app.world().get::<PropRange>(small).unwrap().current
        ),
        (Visibility::Hidden, Visibility::Inherited, 1)
    );
    assert!(!app.world().get::<DirectionalLight>(sun).unwrap().shadow_maps_enabled);
    let tick = changed_tick::<bevy::light::CascadeShadowConfig>(&app, sun);
    advance(&mut app, 201);
    assert_quiet(&app);
    assert_eq!(changed_tick::<bevy::light::CascadeShadowConfig>(&app, sun), tick);
    set_height(&mut app, cam, 351.0);
    advance(&mut app, 201);
    assert_eq!(app.world().get::<PropRange>(tree).unwrap().current, 2);
    set_height(&mut app, cam, 30.0);
    advance(&mut app, 201);
    assert_eq!(
        (*app.world().get::<Visibility>(small).unwrap(), app.world().get::<PropRange>(tree).unwrap().current),
        (Visibility::Inherited, 0)
    );
    assert!(app.world().get::<DirectionalLight>(sun).unwrap().shadow_maps_enabled);
    advance(&mut app, 201);
    assert_quiet(&app);

    let (mut app, cam) = fixture();
    let mesh = app.world_mut().resource_mut::<Assets<GltfMesh>>().add(GltfMesh {
        index: 0,
        name: "fixture".into(),
        extras: None,
        primitives: vec![GltfPrimitive {
            index: 0,
            parent_mesh_index: 0,
            name: "fixture".into(),
            mesh: Handle::default(),
            material: Some(Handle::default()),
            extras: None,
            material_extras: None,
        }],
    });
    let mut named_meshes = bevy::platform::collections::HashMap::default();
    for level in 0..3 {
        named_meshes.insert(format!("Island_0_0_L{level}").into_boxed_str(), mesh.clone());
        for p in placements() {
            named_meshes.insert(format!("{}_L{level}", p.kind).into_boxed_str(), mesh.clone());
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
    assets.props = placements().iter().map(|p| (p.kind.clone(), gltf.clone())).collect();
    assets.spawned = false;
    app.update();
    assert!(app.world().resource::<IslandAssets>().spawned);
    let mut q = app.world_mut().query_filtered::<(&Visibility, &MeshMaterial3d<StandardMaterial>), With<PropRange>>();
    assert_eq!(q.iter(app.world()).count(), 3716);
    assert!(q.iter(app.world()).all(|(v, m)| *v == Visibility::Hidden && m.0 == Handle::default()));
    advance(&mut app, 201);
    let focus =
        focus_on_surface(app.world().get::<Transform>(cam).unwrap(), &app.world().resource::<IslandAssets>().surface);
    let mut q = app.world_mut().query::<(&PropRange, &Visibility)>();
    let mut visible = 0;
    for (p, v) in q.iter(app.world()) {
        let (ev, el) = prop_view_state(p.tree, p.distance, (p.position.xz() - focus.xz()).length(), 30.0);
        assert_eq!((*v, p.current), (ev, el));
        visible += usize::from(*v == Visibility::Inherited);
    }
    assert!(visible > 0);
    advance(&mut app, 201);
    assert_quiet(&app);
}
