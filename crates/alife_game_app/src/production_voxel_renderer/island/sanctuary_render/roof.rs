//! Finish the pavilion's existing timber and close-range thatch once, before extraction.
use super::*;
use bevy::{
    camera::visibility::{VisibilityClass, VisibilityRange},
    mesh::{
        Indices,
        VertexAttributeValues::{Float32x2, Float32x3, Float32x4},
    },
};
use foliage::scatter;
use std::any::TypeId;

const EAVES_Y: f32 = 2.65;
const BEAM: usize = 8 * 4 + 2 * 8;

#[derive(Component)]
pub(super) struct Rafters(pub Entity);

#[derive(Component)]
pub(super) struct Thatch(pub Entity);

fn obscures(pose: &Transform, point: Vec3, margin: f32) -> bool {
    let local = pose.rotation.inverse() * (point - pose.translation) / pose.scale;
    local.x.abs() < 3.8 + margin && local.z.abs() < 3.1 + margin
}

fn crosses_eaves(pose: &Transform, camera: &Transform, lens: &Projection, point: Vec3, margin: f32) -> bool {
    let ray = if matches!(lens, Projection::Perspective(_)) {
        (camera.translation - point).normalize_or_zero()
    } else {
        -*camera.forward()
    };
    let roof_y = pose.translation.y + EAVES_Y * pose.scale.y;
    ray.y > 0.08 && point.y < roof_y && obscures(pose, point + ray * ((roof_y - point.y) / ray.y), margin)
}

fn cut_rafters(
    pose: &Transform,
    camera: &Transform,
    lens: &Projection,
    focus: Vec3,
    targets: impl IntoIterator<Item = Vec3>,
    close: f32,
    shown: bool,
) -> bool {
    // Keep the open frame in the island overview and when looking in
    // through the sides. Only cut it for close views through the roof.
    let margin = if shown { 0. } else { 0.5 };
    let crosses = |point| crosses_eaves(pose, camera, lens, point, margin);
    close < 10. + margin * 3.
        && camera.translation.y > pose.translation.y + 2.9 * pose.scale.y
        && (crosses(focus) || targets.into_iter().any(crosses))
}

/// Test the floor and the sloping roof so both high and grazing camera angles work.
pub(super) fn cutaway(
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    (hand, dock): (Option<Res<god_hand::HandInteraction>>, Option<Res<care_dock::State>>),
    (follow, entities): (Option<Res<Fvr04ProductionCreatureFollowResource>>, Option<Res<BevyEntityMap>>),
    roots: Query<(&Transform, Option<&ProductionCreatureAssemblyRoot>)>,
    mut roofs: Query<(&Thatch, &mut Visibility)>,
    mut frames: Query<(&Rafters, &mut VisibilityClass)>,
) {
    if roofs.is_empty() && frames.is_empty() {
        return;
    }
    let (Ok((camera, lens)), Some(terrain)) = (cameras.single(), terrain) else { return };
    let focus = super::super::focus_on_surface(camera, terrain.0.surface());
    let close = match lens {
        Projection::Perspective(p) => camera.translation.distance(focus) * (0.5 * p.fov).tan() * 2.,
        _ => super::super::view_height(lens),
    };
    let ground = hand.as_deref().and_then(|h| care_dock::hovered_ground(dock.as_deref(), h));
    // During the Follow glide the resident can be in view before the centre
    // ray reaches the building. Match sync_fvr04_camera_follow's live field aim.
    let followed = follow.as_deref().filter(|f| f.enabled).and_then(|f| {
        let id = f.target_stable_id?;
        let (pose, root) = roots.get(entities.as_ref()?.bevy_entity(id)?).ok()?;
        if root?.stable_id != id {
            return None;
        }
        let point = pose.translation + Vec3::Y * 0.70;
        let view = camera.rotation.inverse() * (point - camera.translation);
        let clip = lens.get_clip_from_view() * view.extend(1.);
        (clip.x.abs() <= clip.w && clip.y.abs() <= clip.w && clip.z >= 0. && clip.z <= clip.w).then_some(point)
    });
    for (roof, mut visibility) in &mut roofs {
        let Ok((pose, _)) = roots.get(roof.0) else { continue };
        let was_hidden = *visibility == Visibility::Hidden;
        let margin = if was_hidden { 0.5 } else { 0. };
        let inside = |point| obscures(pose, point, margin) || crosses_eaves(pose, camera, lens, point, margin);
        let see_in = close < 20. + margin * 3.
            && (inside(focus)
                || followed.is_some_and(|p| {
                    camera.translation.y > pose.translation.y + EAVES_Y * pose.scale.y
                        && crosses_eaves(pose, camera, lens, p, margin)
                }))
            || close < 42. && ground.is_some_and(inside);
        visibility.set_if_neq(if see_in { Visibility::Hidden } else { Visibility::Inherited });
    }
    // Bevy queues Mesh3d for cameras by visibility class. Lights collect shadow
    // casters separately by inherited visibility, which stays intact here.
    let mesh = TypeId::of::<Mesh3d>();
    for (frame, mut classes) in &mut frames {
        let Ok((pose, _)) = roots.get(frame.0) else { continue };
        let shown = classes.contains(&mesh);
        let cut = cut_rafters(pose, camera, lens, focus, ground.into_iter().chain(followed), close, shown);
        if cut && shown {
            classes.retain(|id| *id != mesh);
        } else if !cut && !shown {
            classes.push(mesh);
        }
    }
}

// The GLB batches posts, trim, benches and rafters in one timber primitive.
// Partition whole timbers after UV dressing, retaining every vertex attribute
// and the original triangle winding. Leave unfamiliar layouts intact.
pub(super) fn split_rafters(frame: &mut Mesh) -> Option<Mesh> {
    let Float32x3(pts) = frame.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
    let (beams, tail) = pts.as_chunks::<BEAM>();
    if !tail.is_empty() || frame.primitive_topology() != bevy::mesh::PrimitiveTopology::TriangleList {
        return None;
    }
    let overhead: Vec<_> = beams
        .iter()
        .map(|beam| {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for &p in beam {
                min = min.min(Vec3::from_array(p));
                max = max.max(Vec3::from_array(p));
            }
            min.y > 2.9 && (max - min).xz().max_element() > 1.
        })
        .collect();
    let mut lower = Indices::U16(Vec::new());
    let mut upper = Indices::U16(Vec::new());
    {
        let mut indices = frame.try_indices().ok()?.iter();
        while let Some(a) = indices.next() {
            let (b, c) = (indices.next()?, indices.next()?);
            if a / BEAM != b / BEAM || a / BEAM != c / BEAM {
                return None;
            }
            let target = if *overhead.get(a / BEAM)? { &mut upper } else { &mut lower };
            target.extend([a as u32, b as u32, c as u32]);
        }
    }
    if lower.is_empty() || upper.is_empty() {
        return None;
    }
    let rafters = frame.clone().with_inserted_indices(upper);
    frame.insert_indices(lower);
    Some(rafters)
}

pub(super) fn grain(source: &Mesh) -> Option<Mesh> {
    let Float32x3(pts) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
    let mut mesh = source.clone();
    let Float32x2(uv) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)? else { return None };
    if pts.len() != uv.len() || !pts.len().is_multiple_of(BEAM) {
        return None;
    }
    for (i, (p, map)) in pts.as_chunks::<BEAM>().0.iter().zip(uv.as_chunks_mut::<BEAM>().0).enumerate() {
        let seed = i as u32 * 3;
        let (mut u, v, scale) = (scatter(seed), scatter(seed + 1), 1.03 + 0.28 * scatter(seed + 2));
        for k in (0..32).step_by(4) {
            let orig = Vec3::from_array(p[k]);
            let (end, top) = (
                u + orig.distance(Vec3::from_array(p[k + 1])) * scale,
                v - orig.distance(Vec3::from_array(p[k + 3])) * scale,
            );
            map[k..k + 4].copy_from_slice(&[[u, v], [end, v], [end, top], [u, top]]);
            u = end;
        }
    }
    Some(mesh)
}

pub(super) fn finish_reeds(roof: EntityWorldMut) {
    let Some(id) = roof.get::<Children>().and_then(|kids| {
        kids.into_iter().find_map(|&c| {
            roof.world().get::<VisibilityRange>(c)?;
            Some(roof.world().get::<Mesh3d>(c)?.0.id())
        })
    }) else {
        return;
    };
    let mut meshes = roof.into_world_mut().resource_mut::<Assets<Mesh>>();
    let Some(mut mesh) = meshes.get_mut(id) else { return };
    let Ok(Indices::U32(indices)) = mesh.try_indices() else { return };
    let reeds = indices
        .as_chunks::<24>()
        .0
        .iter()
        .enumerate()
        .take_while(|(i, s)| {
            let start = *i as u32 * 9;
            s[0] == start && s[1] == start + 3 && s[20] == start + 8
        })
        .count();
    let Ok(attrs) = mesh.try_attributes_mut() else { return };
    let (mut pos, mut col) = (None, None);
    for (k, v) in attrs {
        if k.id == Mesh::ATTRIBUTE_POSITION.id {
            pos = Some(v);
        } else if k.id == Mesh::ATTRIBUTE_COLOR.id {
            col = Some(v);
        }
    }
    let (Some(Float32x3(pts)), Some(Float32x4(cols))) = (pos, col) else { return };
    for (p, c) in pts.as_chunks_mut::<9>().0.iter_mut().zip(cols.as_chunks_mut::<9>().0).take(reeds) {
        let (shoulder, tip) = (Vec3::from_array(p[4]), Vec3::from_array(p[7]));
        let across = (Vec3::from_array(p[5]) - Vec3::from_array(p[3])).normalize_or_zero();
        let warp = 0.06 * (shoulder.x * 4.5 + shoulder.z * 4.9).sin();
        let cell = ((shoulder + Vec3::new(warp, 0., warp) + Vec3::splat(5.)) * Vec3::new(3.73, 2., 4.13)).as_uvec3();
        let seed = 3 * (cell.x + 64 * cell.z + 4096 * cell.y);
        let tint = Vec3::new(0.48, 0.38, 0.29).lerp(Vec3::new(0.99, 0.96, 0.92), scatter(seed));
        let (lean, cut) =
            (across * (scatter(seed + 1) - 0.5) * 0.046, (shoulder - tip) * (0.04 + 0.39 * scatter(seed + 2)));
        for i in 0..9 {
            let (off, light) = match i / 3 {
                0 => (Vec3::ZERO, 0.59),
                1 => (lean * 0.68, 1.),
                _ => (lean + cut, 0.79),
            };
            p[i] = (Vec3::from_array(p[i]) + off).to_array();
            c[i] = (Vec4::from_array(c[i]).truncate() * tint * light).extend(c[i][3]).to_array();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::PrimitiveTopology;

    #[test]
    fn follow_glide_cuts_the_pavilion_before_the_camera_centres() {
        let terrain = alife_world::WorldTerrain::new(
            alife_world::TerrainData {
                width: 2,
                depth: 2,
                origin_x: -16.,
                origin_z: -16.,
                spacing: 32.,
                heights: vec![0.; 4],
                obstacles: vec![],
                water_level: None,
            },
            default(),
        )
        .unwrap();
        let body = Vec3::new(-1.5, 0.1, -1.5);
        let mode = Fvr03ProductionVoxelCameraMode::OrthographicIsometric;
        // 100 ms into the 400 ms Follow glide from six metres left, same bearing.
        let start = production_follow_camera_transform(mode, 30., body - Vec3::X * 6.);
        let end = production_follow_camera_transform(mode, 30., body);
        let eye = Transform { translation: start.translation.lerp(end.translation, 0.15625), ..end };
        let lens = |height| {
            let mut lens = Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::FixedVertical { viewport_height: height },
                ..OrthographicProjection::default_3d()
            });
            lens.update(1920., 1080.);
            lens
        };
        // The centre ray misses. The resident's ray runs through wall plate 24
        // (z = 2.68..3.0, y = 2.955..3.225) and the thatch above it.
        let aim = body + Vec3::Y * 0.70;
        let plate = aim + *eye.forward() * ((3.09 - aim.y) / eye.forward().y);
        assert!((2.68..3.).contains(&plate.z) && plate.x.abs() < 3.67);

        let mut app = App::new();
        app.add_systems(Update, cutaway)
            .insert_resource(creature_grounding::SelectedTerrain(terrain))
            .init_resource::<god_hand::HandInteraction>();
        let world = app.world_mut();
        let camera = world.spawn((Fvr03ProductionVoxelCamera { mode }, eye, lens(9.8))).id();
        let id = WorldEntityId(1);
        let resident = world
            .spawn((
                ProductionCreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(1), display_only: true },
                Transform::from_translation(body),
            ))
            .id();
        let mut map = BevyEntityMap::default();
        map.bind(resident, id).unwrap();
        world.insert_resource(map);
        world.insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: Some(id) });
        let pavilion = world.spawn(Transform::IDENTITY).id();
        let roof = world.spawn((Thatch(pavilion), Visibility::Inherited)).id();
        let mut classes = VisibilityClass::default();
        classes.push(TypeId::of::<Mesh3d>());
        let frame = world.spawn((Rafters(pavilion), classes)).id();
        let other = world
            .spawn(
                Transform::from_xyz(6., 0., 0.).with_rotation(Quat::from_rotation_y(1.2)).with_scale(Vec3::splat(0.8)),
            )
            .id();
        let neighbour = world.spawn((Thatch(other), Visibility::Inherited)).id();
        let check = |app: &mut App, hidden| {
            app.update();
            let world = app.world();
            let thatch = world.get::<Visibility>(roof) == Some(&Visibility::Hidden);
            let timber = !world.get::<VisibilityClass>(frame).unwrap().contains(&TypeId::of::<Mesh3d>());
            assert_eq!((thatch, timber), (hidden, hidden));
            assert_eq!(world.get::<Visibility>(neighbour), Some(&Visibility::Inherited));
        };
        check(&mut app, false);
        app.world_mut().resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = true;
        check(&mut app, true);
        app.world_mut().resource_mut::<god_hand::HandInteraction>().ground = Some(Vec3::X * 12.);
        check(&mut app, true);
        app.world_mut().entity_mut(camera).insert(lens(30.));
        check(&mut app, false);
        app.world_mut().entity_mut(camera).insert(lens(9.8));
        app.world_mut().get_mut::<Transform>(camera).unwrap().translation.x -= 10.;
        check(&mut app, false);
        app.world_mut().entity_mut(camera).insert(eye);
        app.world_mut().entity_mut(resident).despawn();
        check(&mut app, false);
    }

    #[test]
    fn pavilion_split_keeps_every_post_collar_and_bench_triangle() {
        let glb = bevy::gltf::gltf::Gltf::from_slice(include_bytes!(
            "../../../../assets/landscape/island-v2/sanctuary/hearth_pavilion.glb"
        ))
        .unwrap();
        let timber = glb.meshes().find(|m| m.name() == Some("Frame_Timber_L0")).unwrap();
        let primitive = timber.primitives().next().unwrap();
        let reader = primitive.reader(|_| glb.blob.as_deref());
        let positions: Vec<_> = reader.read_positions().unwrap().collect();
        let uv: Vec<_> = reader.read_tex_coords(0).unwrap().into_f32().collect();
        let original: Vec<_> = reader.read_indices().unwrap().into_u32().collect();
        let source = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
            .with_inserted_indices(Indices::U32(original.clone()));
        let mut lower = grain(&source).unwrap();
        let upper = split_rafters(&mut lower).unwrap();
        // Timbers 24..35 are the four wall plates, six slopes and ridge.
        for (mesh, high) in [(&lower, false), (&upper, true)] {
            let expected = original.iter().copied().filter(|i| (24..35).contains(&(*i as usize / BEAM)) == high);
            assert!(mesh.indices().unwrap().iter().map(|i| i as u32).eq(expected));
        }
    }

    #[test]
    fn close_lead_and_release_cut_the_frame_but_side_and_overview_keep_it() {
        let lens = Projection::Perspective(PerspectiveProjection::default());
        let pose = Transform::from_xyz(95., 9.93, 185.);
        let focus = pose.translation - Vec3::Z * 2.01;
        let eye = Transform::from_translation(focus + Vec3::new(0., 8.25, 3.3));
        let hand = focus + Vec3::X * 1.65;
        let cut = |height, shown, ground| cut_rafters(&pose, &eye, &lens, focus, ground, height, shown);
        assert!(cut(6.3, true, Some(hand)));
        assert!(cut(6.3, false, None));
        assert!(cut(10.5, false, None));
        assert!(!cut(10.5, true, None));
        assert!(!cut(30., false, Some(hand)));
        let side = Transform::from_translation(focus + Vec3::new(0., 4., 14.));
        assert!(!cut_rafters(&pose, &side, &lens, focus, None, 6.3, true));
    }

    #[test]
    fn hand_ray_uses_current_building_pose_and_orthographic_direction() {
        let pose = Transform::from_xyz(-20., 3., 40.)
            .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .with_scale(Vec3::splat(1.5));
        let hand = pose.transform_point(Vec3::X * 3.6);
        let focus = pose.translation + Vec3::X * 7.;
        let eye = Transform::from_translation(focus + Vec3::Y * 50.).looking_at(focus, Vec3::Z);
        let lens = Projection::Orthographic(OrthographicProjection::default_3d());
        let cut = |p: &Transform, ground| cut_rafters(p, &eye, &lens, focus, ground, 7., true);
        assert!(!cut(&pose, None));
        assert!(cut(&pose, Some(hand)));
        assert!(!cut(&Transform::IDENTITY, Some(hand)));
        assert!(!cut(&pose.with_rotation(Quat::IDENTITY), Some(hand)));
    }
}
