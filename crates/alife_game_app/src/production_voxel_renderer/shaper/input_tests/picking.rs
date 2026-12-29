use super::*;
use bevy::shape::Ray3d;

fn roof(world: &HeadlessWorld, kind: &str) -> (u64, Vec3) {
    let village = world.village_snapshot();
    let (&id, p) = village.pieces.iter().find(|(_, p)| p.kind == kind).unwrap();
    let y = world.terrain().unwrap().surface().bed_height(p.x, p.z).unwrap();
    let h = if kind == "studio" { 3.37 } else { 1.43 };
    (id, Vec3::new(p.x, y + h * p.scale, p.z))
}

fn press(world: &HeadlessWorld, camera: Transform, tool: Tool, bodies: Vec<alife_world::WorldObject>) -> App {
    let mut app = path_app(92., true);
    let w = app.world_mut();
    *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
        GlobalTransform::from(camera);
    models::publish(w, Some(world.village_snapshot()));
    w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
        LiveBrainPresentationFrame::try_new(vec![], world.tick(), bodies).unwrap(),
    ));
    let mut tray = w.resource_mut::<Tray>();
    tray.act(Action::Tool(tool));
    tray.grid = true;
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.press(MouseButton::Left);
    mouse.release(MouseButton::Left);
    app.update();
    app
}

#[test]
fn field_view_roofs_beat_ground_even_when_the_kiln_projects_onto_the_studio() {
    let mut world = island_world();
    let saved = serde_json::to_vec(world.village_snapshot().as_ref()).unwrap();
    for restored in [false, true] {
        if restored {
            world.restore_village(Arc::new(serde_json::from_slice(&saved).unwrap())).unwrap();
        }
        for kind in ["studio", "egg_incubator_cradle"] {
            let (id, top) = roof(&world, kind);
            let camera = island::field_view(top - Vec3::Y * 0.70);
            let eye = camera.translation;
            let dir = camera.forward();
            let ground = world
                .terrain()
                .unwrap()
                .surface()
                .ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 4000.)
                .unwrap();
            let village = world.village_snapshot();
            assert!(village.pieces[&id].distance(ground.x, ground.z) > 0.45);
            if kind != "studio" {
                let studio = roof(&world, "studio").0;
                assert!(village.pieces[&studio].distance(ground.x, ground.z) < 0.);
            }
            for tool in [Tool::Move, Tool::Copy, Tool::Remove] {
                let bodies = world
                    .object_snapshot_map()
                    .values()
                    .filter(|o| world.island_care(o.id).is_some_and(|care| care.kind.asset() == "egg_incubator_cradle"))
                    .cloned()
                    .collect();
                let mut app = press(&world, camera, tool, bodies);
                let mut tray = app.world_mut().resource_mut::<Tray>();
                assert!(tray.queued.is_some());
                let batch = tray.actions(&world);
                assert_eq!(tray.preview.as_ref().unwrap().0.kind, kind);
                if tool == Tool::Remove {
                    assert!(matches!(batch.as_slice(), [Shape::Remove(i)] if *i == id));
                } else {
                    assert!(batch.is_empty());
                    assert_eq!(tray.picked, (tool == Tool::Move).then_some(id));
                    assert!(matches!(tray.tool, Tool::Build(i) if STRUCTURES[i] == kind));
                }
                assert!(tray.actions(&world).is_empty());
            }
        }
    }
}

#[test]
fn body_at_the_front_wall_blocks_removal_without_falling_through_or_retargeting() {
    let world = island_world();
    let (id, top) = roof(&world, "egg_incubator_cradle");
    let camera = island::field_view(top - Vec3::Y * 0.70);
    let mut walker = world.entity(world.entity_id("walker").unwrap()).unwrap().clone();
    let at = top - *camera.forward() * 1.5;
    walker.position = Vec3f::new(at.x, at.y - 1.35, at.z);
    let mut app = press(&world, camera, Tool::Remove, vec![walker]);
    // A later frame cannot turn a blocked press into a hit.
    app.world_mut().remove_resource::<LiveBrainPresentationFrameResource>();
    let mut tray = app.world_mut().resource_mut::<Tray>();
    assert!(tray.actions(&world).is_empty() && tray.preview.is_none());

    let mut app = press(&world, camera, Tool::Remove, vec![]);
    let mut moved = world.clone();
    let mut v = moved.village_snapshot();
    Arc::make_mut(&mut v).pieces.remove(&id);
    moved.restore_village(v).unwrap();
    assert!(app.world_mut().resource_mut::<Tray>().actions(&moved).is_empty());
}

#[test]
fn an_eye_level_wall_needs_no_floor_and_terrain_in_front_suppresses_the_rim() {
    let world = island_world();
    let (id, top) = roof(&world, "studio");
    let center = top - Vec3::Y;
    let camera = Transform::from_translation(center + Vec3::X * 6.).looking_at(center, Vec3::Y);
    let ray = Ray3d::new(camera.translation, camera.forward());
    let village = world.village_snapshot();
    let terrain = world.terrain().unwrap().surface();
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    let sample = |ground| {
        selection::sample(village.clone(), terrain, ray, ground, None, &surface, Some(&world)).0.resolve(&village)
    };
    assert_eq!(sample(None), Some(id));
    let uphill = center + Vec3::X * 2.3;
    assert_eq!(selection::footprint(&village, uphill), Some(id));
    assert_eq!(sample(Some(uphill)), None);
}

#[test]
fn exact_footprint_beats_a_nearer_center_in_the_padding_and_survives_a_body_behind() {
    let world = island_world();
    let mut v = Village::default();
    for (id, kind, x) in [(1, "hearth_pavilion", 95.), (2, "camp_lantern", 99.2)] {
        v.pieces.insert(id, Piece { kind: kind.into(), x, z: 185., yaw: 0., scale: 1., born: 0 });
    }
    let at = Vec3::new(98.7, 10., 185.);
    let ray = Ray3d::new(at + Vec3::Y * 8., Dir3::NEG_Y);
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    let mut walker = world.entity(world.entity_id("walker").unwrap()).unwrap().clone();
    for (depth, expected) in [(0.1, None), (0.46, Some(1))] {
        walker.position = Vec3f::new(at.x, at.y - 1.35 - depth, at.z);
        let frame = LiveBrainPresentationFrameResource::from_current_frame(
            LiveBrainPresentationFrame::try_new(vec![], world.tick(), vec![walker.clone()]).unwrap(),
        );
        let (pick, _) = selection::sample(
            Arc::new(v.clone()),
            world.terrain().unwrap().surface(),
            ray,
            Some(at),
            Some(&frame),
            &surface,
            None,
        );
        assert_eq!(pick.resolve(&v), expected);
    }
}

#[test]
fn authored_lantern_token_does_not_block_itself_or_hide_a_second_body() {
    let world = island_world();
    let village = world.village_snapshot();
    let (&id, p) = village.pieces.iter().find(|(_, p)| p.kind == "camp_lantern").unwrap();
    let token = world
        .entity(world.entity_id(&alife_world::island_dressing::island_dressing()[id as usize - 1].id).unwrap())
        .unwrap();
    let at = Vec3::new(p.x, token.position.y, p.z);
    let ray = Ray3d::new(at + Vec3::Y * 8., Dir3::NEG_Y);
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    let mut walker = world.entity(world.entity_id("walker").unwrap()).unwrap().clone();
    walker.position = Vec3f::new(at.x, at.y - 1.35, at.z);
    for (objects, expected) in [(vec![token.clone()], Some(id)), (vec![token.clone(), walker], None)] {
        let frame = LiveBrainPresentationFrameResource::from_current_frame(
            LiveBrainPresentationFrame::try_new(vec![], world.tick(), objects).unwrap(),
        );
        let (pick, _) = selection::sample(
            village.clone(),
            world.terrain().unwrap().surface(),
            ray,
            Some(at),
            Some(&frame),
            &surface,
            None,
        );
        assert_eq!(pick.resolve(&village), expected);
    }
}
