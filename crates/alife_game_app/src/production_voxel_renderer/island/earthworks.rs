//! Mesh projection of the simulation's fine grid. Preserve the source meshes
//! for untouched chunks, rebuilding local detail from the original on undo.
mod paving;
use super::*;
use alife_world::{
    shaping::{self as grid, STEP},
    TerrainSurface,
};
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues as Attr};
use std::sync::Arc;

#[derive(Component)]
pub(super) struct Overlay(pub Handle<Mesh>, pub bool);
#[derive(Component)]
struct Base([Handle<Mesh>; 3]);
#[derive(Resource, Default)]
struct State {
    surface: Option<Arc<TerrainSurface>>,
    water: Option<Entity>,
    paths: [Option<Entity>; 4],
    finishes: [Option<Handle<StandardMaterial>>; 4],
    ready: usize,
}
fn relief_mesh(original: &Mesh, s: &TerrainSurface, center: Vec3) -> Option<Mesh> {
    let Attr::Float32x3(pts) = original.attribute(Mesh::ATTRIBUTE_POSITION)? else { return None };
    let mut table = [0usize; 33 * 33];
    let origin = center.xz() - Vec2::splat(16. * s.spacing);
    for (i, &[x, _, z]) in pts.iter().enumerate() {
        let c = ((Vec2::new(x, z) - origin) / s.spacing).round().clamp(Vec2::ZERO, Vec2::splat(32.)).as_uvec2();
        table[(c.x + c.y * 33) as usize] = i;
    }
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut samples = Vec::new();
    for j in 0..129usize {
        for i in 0..129usize {
            let x = origin.x + i as f32 * STEP;
            let z = origin.y + j as f32 * STEP;
            let h = s.bed_height(x, z).unwrap_or_default();
            let a = (i / 4).min(31) + (j / 4).min(31) * 33;
            let (u, v) = ((i - (i / 4).min(31) * 4) as f32 * 0.25, (j - (j / 4).min(31) * 4) as f32 * 0.25);
            samples.push((
                [table[a], table[a + 1], table[a + 33], table[a + 34]],
                [(1. - u) * (1. - v), u * (1. - v), (1. - u) * v, u * v],
            ));
            let b = positions.len() as u32;
            positions.push([x, h, z]);
            if i < 128 && j < 128 {
                indices.extend([b, b + 129, b + 130, b, b + 130, b + 1]);
            }
        }
    }
    let mut m = Mesh::new(PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_indices(Indices::U32(indices));
    for attr in [Mesh::ATTRIBUTE_UV_0, Mesh::ATTRIBUTE_UV_1] {
        if let Some(Attr::Float32x2(v)) = original.attribute(attr) {
            let uv: Vec<[f32; 2]> = samples
                .iter()
                .map(|(ids, w)| std::array::from_fn(|k| (0..4).map(|i| v[ids[i]][k] * w[i]).sum()))
                .collect();
            m.insert_attribute(attr, uv);
        }
    }
    if let Some(Attr::Float32x4(v)) = original.attribute(Mesh::ATTRIBUTE_COLOR) {
        let col: Vec<[f32; 4]> =
            samples.iter().map(|(ids, w)| std::array::from_fn(|k| (0..4).map(|i| v[ids[i]][k] * w[i]).sum())).collect();
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
    }
    m.compute_smooth_normals();
    Some(m)
}
// The pool mesh and placement rings must agree at shared corners. Fetch each
// neighbor only once even though the four corners share samples.
fn water_quad(s: &TerrainSurface, id: u32) -> Option<[([f32; 3], bool); 4]> {
    let [x, z] = grid::point(id);
    let (i, j) = grid::coords(id);
    let level = |dx: i32, dz: i32| s.water_height_at((i + dx) as f32 * STEP, (j + dz) as f32 * STEP);
    let center = s.water_height_at(x, z)?;
    let [left, right, back, front] = [level(-1, 0), level(1, 0), level(0, -1), level(0, 1)];
    let corner = |dx, dz, a, b| {
        let mut sum = center;
        let mut count = 1.;
        for h in [a, b, level(dx, dz)].into_iter().flatten() {
            sum += h;
            count += 1.;
        }
        ([x + dx as f32 * STEP * 0.5, sum / count, z + dz as f32 * STEP * 0.5], count < 4.)
    };
    Some([
        corner(-1, -1, left, back),
        corner(-1, 1, left, front),
        corner(1, 1, right, front),
        corner(1, -1, right, back),
    ])
}

// One cache per edge of the ribbon, local to the surface being drawn.
pub(in crate::production_voxel_renderer) fn water_sampler(
    s: &TerrainSurface,
) -> impl FnMut(f32, f32) -> Option<f32> + '_ {
    let mut previous = None;
    let mut corners = None;
    move |x, z| {
        if s.flood().depth.is_empty() {
            return None;
        }
        let id = grid::at(x, z);
        if previous != Some(id) {
            corners = water_quad(s, id).map(|quad| quad.map(|([_, h, _], _)| h));
            previous = Some(id);
        }
        let [a, b, c, d] = corners?;
        let [cx, cz] = grid::point(id);
        let u = (x - cx) / STEP + 0.5;
        let v = (z - cz) / STEP + 0.5;
        // Same diagonal and winding as water_sheet. Do not extrapolate
        // the boundary cell beyond the island's finite grid.
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        Some(if v >= u { a * (1. - v) + b * (v - u) + c * u } else { a * (1. - u) + d * (u - v) + c * v })
    }
}

fn water_sheet(s: &TerrainSurface) -> Option<Mesh> {
    let mut pts = vec![];
    let mut colors = vec![];
    let mut idx = vec![];
    for (&id, &depth) in &s.flood().depth {
        let Some(quad) = water_quad(s, id) else { continue };
        let a = pts.len() as u32;
        for ([u, h, v], shore) in quad {
            let rgb = if shore { [0.23, 0.58, 0.54] } else { [0.028, 0.28, 0.34] };
            let grain = 0.95 + 0.05 * (u * 19. + v * 13.).sin();
            pts.push([u, h, v]);
            colors.push([rgb[0] * grain, rgb[1] * grain, rgb[2] * grain, (0.58 + depth * 0.25).min(0.88)]);
        }
        idx.extend([a, a + 1, a + 2, a, a + 2, a + 3]);
    }
    if pts.is_empty() {
        return None;
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pts)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(idx));
    mesh.compute_smooth_normals();
    Some(mesh)
}
fn replace(
    world: &mut World,
    e: &mut Option<Entity>,
    mesh: Option<Mesh>,
    material: impl FnOnce(&mut World) -> Handle<StandardMaterial>,
) {
    let Some(mesh) = mesh else {
        if let Some(old) = e.take() {
            let _ = world.despawn(old);
        }
        return;
    };
    let h = world.resource_mut::<Assets<Mesh>>().add(mesh);
    if let Some(id) = *e {
        if let Ok(mut entity) = world.get_entity_mut(id) {
            entity.insert(Mesh3d(h)).remove::<bevy::camera::primitives::Aabb>();
            return;
        }
    }
    let mat = material(world);
    *e = Some(
        world
            .spawn((
                Mesh3d(h),
                MeshMaterial3d(mat),
                NotShadowCaster,
                Transform::default(),
                Fvr04ProductionRuntimeSceneRoot,
            ))
            .id(),
    );
}
fn trim(mesh: &Mesh, tf: &GlobalTransform, s: &TerrainSurface, water: bool) -> Option<Mesh> {
    let Attr::Float32x3(pts) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)? else { return None };
    let indices: Vec<_> = mesh.indices().map(|i| i.iter().collect()).unwrap_or_else(|| (0..pts.len()).collect());
    let mut keep = vec![];
    // The surface-detail export stores each blade or pebble as a contiguous
    // run of connected triangles. Never leave the tip when its base is cut.
    // Water is a continuous sheet and still clips one triangle at a time.
    let triangles = indices.as_chunks::<3>().0;
    for piece in triangles.chunk_by(|a, b| !water && a.iter().any(|i| b.contains(i))) {
        let touched = piece.iter().any(|&[a, b, c]| {
            let p = tf.transform_point((Vec3::from(pts[a]) + Vec3::from(pts[b]) + Vec3::from(pts[c])) / 3.);
            let k = grid::at(p.x, p.z);
            if water {
                s.flood().depth.contains_key(&k)
            } else {
                s.relief().finish.contains_key(&k) || s.relief().heights.contains_key(&k)
            }
        });
        if !touched {
            keep.extend(piece.as_flattened().iter().map(|&i| i as u32));
        }
    }
    (keep.len() != indices.len()).then(|| mesh.clone().with_inserted_indices(Indices::U32(keep)))
}
pub(in crate::production_voxel_renderer) fn sync(world: &mut World) {
    let Some(runtime) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() else { return };
    let sim = runtime.runtime.world();
    let Some(terrain) =
        sim.terrain().filter(|_| sim.island_dressing_state().is_some_and(|d| d.village.is_some())).cloned()
    else {
        world.remove_resource::<State>();
        return;
    };
    let s = terrain.surface().clone();
    let mut state = world.remove_resource::<State>().unwrap_or_default();
    let count = world.query_filtered::<Entity, Or<(With<TerrainLod>, With<Overlay>)>>().iter(world).count();
    let fresh = state.ready != count;
    if !fresh && state.surface.as_ref().is_some_and(|v| Arc::ptr_eq(v, &s)) {
        world.insert_resource(state);
        return;
    }
    let changed = fresh
        || state.surface.as_ref().is_none_or(|v| !std::ptr::eq(v.relief(), s.relief()) && v.relief() != s.relief());
    let wet = fresh || state.surface.as_ref().is_none_or(|v| v.flood().depth.keys().ne(s.flood().depth.keys()));
    if let Some(mut t) = world.get_resource_mut::<creature_grounding::SelectedTerrain>() {
        t.0 = terrain;
    }
    if let Some(mut t) = world.get_resource_mut::<creature_grounding::RenderedTerrainSurface>() {
        t.set_surface(Some(s.clone()));
    }
    if let Some(mut a) = world.get_resource_mut::<IslandAssets>() {
        a.surface = s.clone();
    }
    if let Some(mut b) = world.get_resource_mut::<water_surface::BakedWater>() {
        b.edited = Some(s.clone());
    }
    if changed {
        let chunks: Vec<_> = world
            .query::<(Entity, &TerrainLod, Option<&Base>)>()
            .iter(world)
            .map(|(e, l, b)| (e, l.center, b.map_or_else(|| l.meshes.clone(), |b| b.0.clone()), b.is_some()))
            .collect();
        for (e, c, base, edited) in chunks {
            let near = |k: &u32| {
                let [x, z] = grid::point(*k);
                (x - c.x).abs() <= 45.01 && (z - c.z).abs() <= 45.01
            };
            let raised = s.relief().heights.keys().any(near);
            let paved = s.relief().finish.keys().any(near);
            if !raised && !paved && !edited {
                continue;
            }
            if !fresh
                && edited
                && state.surface.as_ref().is_some_and(|old| {
                    old.relief().finish.keys().any(near) == paved
                        && old.relief().heights.iter().filter(|(k, _)| near(k)).eq(s
                            .relief()
                            .heights
                            .iter()
                            .filter(|(k, _)| near(k)))
                })
            {
                continue;
            }
            let mut meshes = world.resource_mut::<Assets<Mesh>>();
            let next = if raised {
                let Some(m) = meshes.get(&base[0]).and_then(|m| relief_mesh(m, &s, c)) else { continue };
                let h = meshes.add(m);
                std::array::from_fn(|_| h.clone())
            } else if paved {
                // Match the path's triangles when a distant chunk would otherwise simplify.
                std::array::from_fn(|_| base[0].clone())
            } else {
                base.clone()
            };
            let mut lod = world.get_mut::<TerrainLod>(e).unwrap();
            lod.meshes = next;
            let mesh = lod.meshes[lod.current].clone();
            world.entity_mut(e).insert((Mesh3d(mesh), Base(base))).remove::<bevy::camera::primitives::Aabb>();
        }
        for (index, mesh) in paving::meshes(&s).into_iter().enumerate() {
            replace(world, &mut state.paths[index], mesh, |world| {
                state.finishes[index].get_or_insert_with(|| paving::material(world, index)).clone()
            });
        }
    }
    if changed || wet {
        let items: Vec<_> = world
            .query::<(Entity, &Overlay, &GlobalTransform)>()
            .iter(world)
            .filter(|(_, o, _)| if o.1 { wet } else { changed })
            .map(|(e, o, t)| (e, o.0.clone(), o.1, *t))
            .collect();
        for (e, h, w, t) in items {
            let mut meshes = world.resource_mut::<Assets<Mesh>>();
            let next = meshes.get(&h).and_then(|m| trim(m, &t, &s, w)).map(|m| meshes.add(m)).unwrap_or(h);
            world.entity_mut(e).insert(Mesh3d(next));
        }
    }
    replace(world, &mut state.water, water_sheet(&s), |world| {
        world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.23,
            cull_mode: None,
            ..default()
        })
    });
    state.ready = count;
    state.surface = Some(s);
    world.insert_resource(state);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_world::{create_canonical_new_game, shaping::Brush, CanonicalNewGameConfig, Shape};

    #[test]
    fn lowering_a_flagstone_path_removes_the_whole_blade_and_undo_restores_it() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let f = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &f).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let k = grid::cell(48, 181);
        let [x, z] = grid::point(k);
        let start = grid::point(k - 5);
        let end = grid::point(k + 5);
        w.shape_island(Shape::Path { tool: Brush::Stone, start, end, radius: 1.4 }).unwrap();
        let before = w.terrain().unwrap().surface().bed_height(x, z).unwrap();

        // Groundcover_5_6_meadow, vertices 234..=242 and a separate triangle
        // outside the cut. Only the first two face centres fall in the brush.
        let cover = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![
                    [33.9149, 12.3068, 128.9684],
                    [33.8994, 12.3099, 128.9778],
                    [33.9407, 12.4176, 129.0013],
                    [33.9139, 12.4236, 129.0164],
                    [33.9657, 12.4779, 129.0563],
                    [33.9423, 12.4831, 129.0686],
                    [33.9831, 12.4768, 129.1088],
                    [33.9696, 12.4797, 129.1156],
                    [33.9929, 12.4547, 129.1519],
                    [33.5509, 12.1906, 130.6056],
                    [33.5487, 12.1910, 130.5999],
                    [33.5236, 12.2591, 130.6098],
                ],
            )
            .with_inserted_indices(Indices::U32(vec![
                0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4, 4, 5, 7, 4, 7, 6, 6, 7, 8, 9, 10, 11,
            ]));
        let check = |w: &alife_world::HeadlessWorld, lowered: bool| {
            let terrain = w.terrain().unwrap();
            let s = terrain.surface();
            let bed = s.bed_height(x, z).unwrap();
            assert!((bed - if lowered { before - 0.45 } else { before }).abs() < 1e-5);
            assert_eq!(s.relief().finish.get(&k), Some(&2));
            let at = |[x, z]: [f32; 2]| alife_core::Vec3f::new(x, s.height(x, z).unwrap(), z);
            assert!(terrain.resolve_move(at(start), at(end)).is_some());
            let [_, Some(path), _, _] = paving::meshes(s) else { panic!("missing flagstone") };
            let Some(Attr::Float32x3(pts)) = path.attribute(Mesh::ATTRIBUTE_POSITION) else { panic!() };
            assert!(pts.iter().any(|&[u, y, v]| u == x && v == z && (y - bed - 0.026).abs() < 1e-5));
            let trimmed = trim(&cover, &GlobalTransform::IDENTITY, s, false);
            if lowered {
                assert_eq!(trimmed.unwrap().indices().unwrap().iter().collect::<Vec<_>>(), [9, 10, 11]);
            } else {
                assert!(trimmed.is_none());
            }
        };
        check(&w, false);
        let undo = w
            .shape_island(Shape::Paint {
                tool: Brush::Lower,
                center: [x, z],
                radius: 1.9,
                strength: 0.45,
                softness: 0.65,
                target: before,
            })
            .unwrap();
        let redo = w.village_snapshot();
        check(&w, true);
        w.restore_village(undo).unwrap();
        check(&w, false);
        w.restore_village(redo).unwrap();
        check(&w, true);
    }

    #[test]
    fn edited_chunk_tracks_world_heights_and_painted_surfaces() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let f = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &f).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let center = [64. * STEP, 192. * STEP];
        let paint = |tool| Shape::Paint { center, tool, radius: 2.1, strength: 0.6, softness: 0.5, target: 0. };
        let height =
            |w: &alife_world::HeadlessWorld| w.terrain().unwrap().surface().bed_height(center[0], center[1]).unwrap();
        let before = height(&w);
        let original = w.shape_island(paint(Brush::Raise)).unwrap();
        assert!(height(&w) > before);
        w.shape_island(paint(Brush::Stone)).unwrap();
        w.shape_island(paint(Brush::Water)).unwrap();
        let surface = w.terrain().unwrap().surface();
        let source = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0., 0., 0.]])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.]]);
        let mesh = relief_mesh(&source, surface, Vec3::new(center[0], 0., center[1])).unwrap();
        let Some(Attr::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { panic!() };
        assert_eq!(positions[64 * 129 + 64], [center[0], height(&w), center[1]]);
        assert!(water_sheet(surface).is_some());
        let [None, Some(path), None, None] = paving::meshes(surface) else { panic!("expected only flagstone") };
        assert!(path.contains_attribute(Mesh::ATTRIBUTE_TANGENT));
        let Some(Attr::Float32x4(tint)) = path.attribute(Mesh::ATTRIBUTE_COLOR) else { panic!() };
        assert!(tint.iter().any(|c| c[3] > 0. && c[3] < 1.));
        assert!(tint.iter().any(|c| c[3] == 1.));
        w.restore_village(original).unwrap();
        assert_eq!(height(&w), before);
        let surface = w.terrain().unwrap().surface();
        assert!(water_sheet(surface).is_none() && paving::meshes(surface).iter().all(Option::is_none));
    }
}
