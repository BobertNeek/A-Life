use super::*;
use bevy::asset::AssetId;
use creature_grounding::SelectedTerrain;

fn setup(tool: Tool) -> World {
    let mut w = World::new();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Assets<Mesh>>();
    w.init_resource::<Assets<StandardMaterial>>();
    w.insert_resource(SelectedTerrain(alife_world::island_v2_terrain()));
    w.insert_resource(Tray { open: true, pointer: Some(Vec3::new(88., 30., 195.)), radius: 1.4, tool, ..default() });
    w
}

fn marker(w: &World, entity: Entity) -> (Entity, AssetId<Mesh>) {
    let id = w.get::<Mesh3d>(entity).unwrap().0.id();
    assert!(w.resource::<Assets<Mesh>>().get(id).is_some());
    (entity, id)
}

fn render(w: &mut World) -> (Entity, AssetId<Mesh>) {
    project_with(w, |_, _| None);
    marker(w, w.resource::<Stage>().ring.unwrap())
}

fn load(w: &World) -> (Entity, AssetId<Mesh>) {
    marker(w, w.resource::<Stage>().load.unwrap())
}

#[test]
fn stationary_worker_frames_reuse_both_meshes_and_move_the_load_independently() {
    let mut w = setup(Tool::Brush(Brush::Scoop));
    w.resource_mut::<Tray>().clay = 1.;
    let ring = render(&mut w);
    let ball = load(&w);
    let count = w.resource::<Assets<Mesh>>().len();
    publish(&mut w, Some(Arc::new(Village::default())));
    for _ in 0..3 {
        assert_eq!(render(&mut w), ring);
        assert_eq!(load(&w), ball);
    }
    assert_eq!(w.resource::<Assets<Mesh>>().len(), count);
    let at = Vec3::new(89., 31., 195.);
    w.resource_mut::<Tray>().pointer = Some(at);
    w.resource_mut::<Tray>().tool = Tool::Brush(Brush::Pour);
    let moved = render(&mut w);
    assert_ne!(moved.1, ring.1);
    assert_eq!(load(&w), ball);
    assert_eq!(w.get::<Transform>(ball.0).unwrap().translation, at + Vec3::Y * 2.);
    w.resource_mut::<Tray>().clay = 2.;
    assert_eq!(render(&mut w), moved);
    let larger = load(&w);
    assert_ne!(larger.1, ball.1);
    w.resource_mut::<Tray>().clay = 0.;
    assert_eq!(render(&mut w), moved);
    assert!(w.get_entity(larger.0).is_err());
    assert!(w.resource::<Stage>().load.is_none());
}

#[test]
fn ramp_radius_and_bridge_footprint_change_geometry_but_validity_only_changes_color() {
    let mut w = setup(Tool::Brush(Brush::Ramp));
    let circle = render(&mut w);
    w.resource_mut::<Tray>().radius = 2.;
    let wide = render(&mut w);
    assert_ne!(circle.1, wide.1);
    w.resource_mut::<Tray>().ramp = Some(Vec3::new(82., 30., 195.));
    let ramp = render(&mut w);
    assert_ne!(ramp.1, wide.1);
    w.resource_mut::<Tray>().ramp.as_mut().unwrap().z += 1.;
    assert_ne!(render(&mut w).1, ramp.1);
    w.resource_mut::<Tray>().tool = Tool::Build(0);
    let p = Piece { kind: "wooden_bridge".into(), x: 88., z: 195., yaw: 0., scale: 1., born: 0 };
    w.resource_mut::<Tray>().preview = Some((p, true));
    let bridge = render(&mut w);
    w.resource_mut::<Tray>().preview.as_mut().unwrap().1 = false;
    assert_eq!(render(&mut w), bridge);
    assert_eq!(w.get::<MeshMaterial3d<StandardMaterial>>(bridge.0).unwrap().0, w.resource::<Stage>().colors[5]);
    w.resource_mut::<Tray>().preview.as_mut().unwrap().0.yaw = 0.5;
    let turned = render(&mut w);
    assert_ne!(turned.1, bridge.1);
    w.resource_mut::<Tray>().preview.as_mut().unwrap().0.scale = 0.7;
    assert_ne!(render(&mut w).1, turned.1);
}

#[test]
fn fixed_pointer_tracks_actual_bed_and_water_edits() {
    let mut scene = input_tests::island_world();
    let mut w = setup(Tool::Brush(Brush::Raise));
    let mut draw = |scene: &HeadlessWorld| {
        w.insert_resource(SelectedTerrain(scene.terrain().unwrap().clone()));
        let (_, id) = render(&mut w);
        let mesh = w.resource::<Assets<Mesh>>().get(id).unwrap();
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(vertices)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing outline");
        };
        (id, vertices.clone())
    };
    let mut previous = draw(&scene);
    for tool in [Brush::Raise, Brush::Water] {
        scene
            .shape_island(Shape::Paint {
                tool,
                center: [88., 195.],
                radius: 1.4,
                strength: 1.5,
                softness: 0.65,
                target: 0.,
            })
            .unwrap();
        let current = draw(&scene);
        assert_ne!(previous.0, current.0);
        assert!(previous.1 != current.1, "unchanged outline after {tool:?}");
        assert_eq!(draw(&scene).0, current.0);
        previous = current;
    }
}

#[test]
fn missing_assets_and_scene_roots_are_repaired_and_hidden_markers_are_dropped() {
    let mut w = setup(Tool::Brush(Brush::Scoop));
    w.resource_mut::<Tray>().clay = 1.;
    let ring = render(&mut w);
    let ball = load(&w);
    let color = w.get::<MeshMaterial3d<StandardMaterial>>(ring.0).unwrap().0.id();
    w.resource_mut::<Assets<StandardMaterial>>().remove(color);
    w.entity_mut(ball.0).remove::<MeshMaterial3d<StandardMaterial>>();
    assert_eq!(render(&mut w), ring);
    for e in [ring.0, ball.0] {
        let mat = w.get::<MeshMaterial3d<StandardMaterial>>(e).unwrap();
        assert!(w.resource::<Assets<StandardMaterial>>().get(&mat.0).is_some());
    }
    w.resource_mut::<Assets<Mesh>>().remove(ring.1);
    let _ = w.despawn(ball.0);
    let repaired = render(&mut w);
    assert_ne!(repaired.1, ring.1);
    let next = load(&w);
    assert_ne!(next.0, ball.0);
    w.resource_mut::<Tray>().block = true;
    project_with(&mut w, |_, _| None);
    assert!(w.get_entity(repaired.0).is_err() && w.get_entity(next.0).is_err());
    w.resource_mut::<Tray>().block = false;
    let reopened = render(&mut w);
    let ball = load(&w);
    w.remove_resource::<SelectedTerrain>();
    project_with(&mut w, |_, _| None);
    assert!(w.get_entity(reopened.0).is_err() && w.get_entity(ball.0).is_err());
    assert!(!w.contains_resource::<Stage>());
}
