use super::*;

pub(super) fn model(kind: &str) -> Vec<(String, Mesh)> {
    let row = alife_world::island_dressing::island_dressing().iter().find(|r| r.kind == kind).unwrap();
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(&row.asset);
    let glb = bevy::gltf::gltf::Gltf::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let mut parts = Vec::new();
    for node in glb.scenes().next().unwrap().nodes() {
        let mesh = node.mesh().unwrap();
        assert_eq!(node.transform().matrix(), Mat4::IDENTITY.to_cols_array_2d());
        assert_eq!(mesh.primitives().count(), 1);
        let prim = mesh.primitives().next().unwrap();
        let data = prim.reader(|_| glb.blob.as_deref());
        let positions: Vec<_> = data.read_positions().unwrap().collect();
        let indices = data.read_indices().unwrap().into_u32().collect();
        parts.push((
            mesh.name().unwrap().to_owned(),
            Mesh::new(PrimitiveTopology::TriangleList, default())
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
                .with_inserted_indices(Indices::U32(indices)),
        ));
    }
    parts.sort_by(|a, b| a.0.cmp(&b.0));
    parts
}

fn points(mesh: &Mesh) -> &[[f32; 3]] {
    let Some(Float32x3(p)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { panic!() };
    p
}

#[test]
fn every_planted_tree_branches_before_leafing_out_and_finishes_at_its_original_vertices() {
    for &kind in &FLORA[..9] {
        let parts = model(kind);
        let sources: Vec<_> = parts.iter().map(|(name, mesh)| (name.as_str(), mesh)).collect();
        let mut form = Form::new(&sources).unwrap_or_else(|| panic!("cannot rig {kind}"));
        let rest: Vec<_> = parts.iter().flat_map(|(_, mesh)| points(mesh)).copied().collect();
        let mut leaves = Vec::new();
        let mut fruit = Vec::new();
        let mut wood = Vec::new();
        let mut start = 0;
        for (name, mesh) in &parts {
            let end = start + points(mesh).len();
            if name.starts_with("Canopy_") {
                leaves.extend((start..end).step_by(7));
            } else if name.starts_with("Fruit_") {
                fruit.extend((start..end).step_by(56));
            } else {
                wood.extend(
                    mesh.indices()
                        .unwrap()
                        .iter()
                        .collect::<Vec<_>>()
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|v| [v[0] + start, v[1] + start, v[2] + start]),
                );
            }
            start = end;
        }
        assert!(!leaves.is_empty());
        assert_eq!(!fruit.is_empty(), kind.ends_with("_tree"));
        let mut previous = 0.;
        let mut counts = Vec::new();
        for age in [0.11, 0.17, 0.29, 0.48, 0.72, 0.94, 1.] {
            let leader = form.grow(age);
            if age == 0.48 {
                // A reopened island projects its saved age directly, without
                // replaying earlier frames or remembering their pose.
                let mut fresh = Form::new(&sources).unwrap();
                assert_eq!(fresh.grow(age), leader);
                assert!(fresh.positions == form.positions, "{kind} changed silhouette after reopening");
            }
            assert!(leader[0].y.abs() < 0.001 && leader[3].y + 1e-5 >= previous, "{kind} at {age}");
            previous = leader[3].y;
            let p = |i: usize| Vec3::from_array(form.positions[i]);
            let visible = |sprays: &[usize]| sprays.iter().filter(|&&j| p(j).distance(p(j + 1)) > 0.0001).count();
            let bark =
                wood.iter().filter(|&&[a, b, c]| (p(b) - p(a)).cross(p(c) - p(a)).length_squared() > 1e-13).count();
            counts.push((bark, visible(&leaves), visible(&fruit)));
            assert!(form.positions.iter().flatten().all(|v| v.is_finite()));
        }
        let [start, stem, fork, sapling, crown, late, full] = counts[..] else { unreachable!() };
        assert_eq!(start, (0, 0, 0), "{kind}");
        assert!(stem.0 > 0 && stem.0 < fork.0 && fork.0 < sapling.0, "{kind} {counts:?}");
        assert!(fork.1 == 0 && sapling.1 > 0 && sapling.1 < crown.1 && crown.1 < full.1, "{kind} {counts:?}");
        assert_eq!(crown.2, 0);
        assert_eq!((full.1, late.2), (leaves.len(), fruit.len()));
        assert!(
            rest.iter()
                .zip(&form.positions)
                .all(|(&a, &b)| Vec3::from_array(a).distance(Vec3::from_array(b)) < 0.00001),
            "{kind}"
        );
    }
}

#[test]
fn advancing_oaks_keep_the_unchanged_cohorts_mesh_after_an_exact_age_hit() {
    let mut w = World::new();
    w.init_resource::<Assets<Mesh>>();
    w.init_resource::<Assets<StandardMaterial>>();
    let mut nursery = Nursery::default();
    let roots = [(); 3].map(|_| w.spawn_empty().id());
    let project = |w: &mut World, nursery: &mut Nursery, a, b| {
        for (root, age) in roots.into_iter().zip([a, a, b]) {
            nursery.project(w, root, "hearth_oak", age);
        }
        nursery.finish_frame();
    };
    project(&mut w, &mut nursery, 0.02, 0.04);
    let shoots = roots.map(|root| nursery.growing[&root].shoot.unwrap());
    let handles = |w: &World| shoots.map(|e| w.get::<Mesh3d>(e).unwrap().0.id());
    for (hit, next, held) in [(0.04, 0.05, 0.06), (0.06, 0.07, 0.08)] {
        let previous = handles(&w)[2];
        project(&mut w, &mut nursery, hit, held);
        let before = handles(&w);
        assert_eq!([before[0], before[1]], [previous; 2]);
        assert_ne!(before[0], before[2]);

        w.clear_trackers();
        project(&mut w, &mut nursery, next, held);
        assert_eq!(handles(&w), before);
        for (i, e) in shoots.into_iter().enumerate() {
            let bounds = w.entity(e).get_ref::<Aabb>().unwrap();
            assert_eq!(bounds.is_changed(), i < 2);
            assert_eq!(Some(*bounds), w.resource::<Assets<Mesh>>().get(before[i]).unwrap().get_aabb());
        }

        w.clear_trackers();
        project(&mut w, &mut nursery, next, held);
        assert!(!w.is_resource_changed::<Assets<Mesh>>());
        for e in shoots {
            assert!(!w.entity(e).get_ref::<Mesh3d>().unwrap().is_changed());
            assert!(!w.entity(e).get_ref::<Aabb>().unwrap().is_changed());
        }
    }
}

#[test]
fn grouped_oaks_can_split_ages_regrow_and_be_undone_while_the_glb_stays_pristine() {
    let mut w = World::new();
    w.init_resource::<Assets<Mesh>>();
    w.init_resource::<Assets<StandardMaterial>>();
    w.init_resource::<Time<Real>>();
    w.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    w.insert_resource(Tray { open: true, tool: Tool::Grow(1), pointer: Some(Vec3::new(89., 0., 193.)), ..default() });
    let render = |w: &mut World, v: &Village| {
        publish(w, Some(Arc::new(v.clone())));
        project_with(w, |w, p| {
            assert_eq!(p.kind, "hearth_oak");
            Some(w.spawn((Transform::default(), Visibility::Inherited)).id())
        });
    };
    let mut village = Village::default();
    render(&mut w, &village);
    let preview = w.resource::<Stage>().ghost.as_ref().unwrap().0;
    assert!(w.get::<Mesh3d>(preview).is_some());
    for id in [1, 2] {
        village.pieces.insert(
            id,
            Piece { kind: "hearth_oak".into(), x: 87. + 2. * id as f32, z: 193., yaw: 0.1, scale: 1., born: 0 },
        );
        village.growth.insert(id, 0.03);
    }
    render(&mut w, &village);
    let stage = w.resource::<Stage>();
    assert!(stage.ghost.is_none() && w.get_entity(preview).is_err());
    let roots = [1, 2].map(|id| stage.roots[&id].0);
    let shoots = roots.map(|e| stage.nursery.growing[&e].shoot.unwrap());
    assert_eq!(w.get::<Visibility>(roots[0]), Some(&Visibility::Hidden));
    assert_eq!(w.get::<Visibility>(shoots[0]), Some(&Visibility::Visible));
    assert_eq!(w.get::<Mesh3d>(shoots[0]), w.get::<Mesh3d>(shoots[1]));
    let mut original = Vec::new();
    for (name, mesh) in model("hearth_oak") {
        let handle = w.resource_mut::<Assets<Mesh>>().add(mesh.clone());
        let children = roots.map(|e| w.spawn((ChildOf(e), GltfMeshName(name.clone()), Mesh3d(handle.clone()))).id());
        original.push((mesh, handle, children));
    }
    let pair = |w: &World| original[0].2.map(|e| w.get::<Mesh3d>(e).unwrap().0.clone());
    for (u, v) in [(0.41, 0.41), (0.74, 0.42), (0.26, 0.26), (0.13, 0.78)] {
        village.growth.insert(1, u);
        village.growth.insert(2, v);
        render(&mut w, &village);
        let [a, b] = pair(&w);
        assert_eq!(a == b, u == v);
        assert_ne!(a, original[0].1);
        assert_eq!(w.get::<Visibility>(roots[1]), Some(&Visibility::Inherited));
        assert_eq!(w.get::<Transform>(roots[0]).unwrap().scale, Vec3::ONE);
        assert_eq!(w.resource::<Stage>().nursery.species["hearth_oak"].frames.len(), if u == v { 1 } else { 2 });
        w.clear_trackers();
        render(&mut w, &village);
        for (rest, src, children) in &original {
            for &e in children {
                assert!(!w.entity(e).get_ref::<Mesh3d>().unwrap().is_changed());
                assert!(!w.entity(e).get_ref::<Aabb>().unwrap().is_changed());
            }
            assert_eq!(points(rest), points(w.resource::<Assets<Mesh>>().get(src).unwrap()));
        }
    }
    village.growth.clear();
    render(&mut w, &village);
    for (_, src, children) in &original {
        for &e in children {
            assert_eq!(&w.get::<Mesh3d>(e).unwrap().0, src);
        }
    }
    assert!(w.resource::<Stage>().nursery.species.is_empty());
    assert!(shoots.iter().all(|&e| w.get_entity(e).is_err()));
    village.growth.insert(2, 0.09);
    render(&mut w, &village);
    let shoot = w.resource::<Stage>().nursery.growing[&roots[1]].shoot.unwrap();
    render(&mut w, &Village::default());
    assert!(w.resource::<Stage>().nursery.growing.is_empty());
    assert!(w.get_entity(shoot).is_err() && roots.iter().all(|&e| w.get_entity(e).is_err()));
}
