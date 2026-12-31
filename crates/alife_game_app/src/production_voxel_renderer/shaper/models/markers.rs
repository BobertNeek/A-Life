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
