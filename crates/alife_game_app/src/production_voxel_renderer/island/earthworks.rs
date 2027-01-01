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

use bevy::pbr::{ExtendedMaterial, Material, MaterialExtension, MaterialPlugin};
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

type ChannelWater = ExtendedMaterial<StandardMaterial, Current>;

#[derive(Asset, TypePath, Clone, AsBindGroup)]
struct Current {
    #[uniform(100)]
    froth: f32,
}
impl MaterialExtension for Current {
    fn fragment_shader() -> ShaderRef {
        "shaders/shaper_water.wesl".into()
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<ChannelWater>::default());
}

// Expose humus, warm clay and then pale mineral bands at their actual
// depth below the unedited surface. Paint and undo still use the source mesh.
fn stratum(rgb: [f32; 4], [x, y, z]: [f32; 3], base: f32) -> [f32; 4] {
    let depth = base - y;
    let reveal = ((depth.abs() - 0.035) * 3.4).clamp(0., 1.);
    let band = (y * 8. + (x * 0.73 + z * 0.58).sin() * 1.6).sin();
    let stone = ((depth - 1.35 + 0.12 * band) * 0.85).clamp(0., 1.);
    let clay = Vec3::new(0.28, 0.105, 0.047).lerp(Vec3::new(0.54, 0.24, 0.09), ((depth - 0.2) * 1.6).clamp(0., 1.));
    let pigment = clay.lerp(Vec3::new(0.49, 0.36, 0.22), stone) * (1. + 0.13 * band);
    Vec4::from(rgb).truncate().lerp(pigment, reveal).extend(rgb[3]).to_array()
}
#[derive(Component)]
pub(super) struct Overlay(pub Handle<Mesh>, pub bool);
#[derive(Component)]
struct Base([Handle<Mesh>; 3]);
#[derive(Resource, Default)]
struct State {
    surface: Option<Arc<TerrainSurface>>,
    water: Option<Entity>,
    spray: Option<Entity>,
    banks: Option<Entity>,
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
        let Some(Attr::Float32x3(points)) = m.attribute(Mesh::ATTRIBUTE_POSITION) else { return None };
        let col: Vec<[f32; 4]> = samples
            .iter()
            .zip(points)
            .map(|((ids, w), &p)| {
                let rgb = std::array::from_fn(|k| (0..4).map(|i| v[ids[i]][k] * w[i]).sum());
                stratum(rgb, p, s.base_height(p[0], p[2]).unwrap_or(p[1]))
            })
            .collect();
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
    }
    m.compute_smooth_normals();
    // glTF supplies tangents for normal-mapped ground. Dropping them on the
    // first cut forces a different render pipeline to compile mid-stroke and
    // leaves the whole chunk invisible. Keep the UV direction and handedness.
    if let Some(Attr::Float32x4(source)) = original.attribute(Mesh::ATTRIBUTE_TANGENT) {
        let Attr::Float32x3(normals) = m.attribute(Mesh::ATTRIBUTE_NORMAL)? else { return None };
        let tangents: Vec<_> = samples
            .iter()
            .zip(normals)
            .map(|((ids, weights), &normal)| {
                let n = Vec3::from(normal);
                let mut tangent = Vec4::ZERO;
                for k in 0..4 {
                    tangent += Vec4::from(source[ids[k]]) * weights[k];
                }
                let t = tangent.truncate();
                (t - n * n.dot(t)).normalize_or(Vec3::X).extend(tangent.w.signum()).to_array()
            })
            .collect();
        m.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
    }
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

// Only the dry side of an exposed edge gets the damp silt band. Conform
// both ends to the edited bed so the bank follows cuts and vanishes on drain.
fn banks(s: &TerrainSurface) -> Option<Mesh> {
    let mut pts = vec![];
    let mut colors = vec![];
    let mut idx = vec![];
    for &id in s.flood().depth.keys() {
        let [x, z] = grid::point(id);
        let Some(level) = s.water_height_at(x, z) else { continue };
        for dir in [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y] {
            let neighbor = Vec2::new(x, z) + dir * STEP;
            if s.water_height_at(neighbor.x, neighbor.y).is_some() {
                continue;
            }
            let along = Vec2::new(-dir.y, dir.x);
            let a = pts.len() as u32;
            for (u, v, opacity) in [(0.31, -0.5, 0.66), (0.31, 0.5, 0.66), (1.32, 0.5, 0.), (1.32, -0.5, 0.)] {
                let p = Vec2::new(x, z) + (dir * u + along * v) * STEP;
                let h = s.bed_height(p.x, p.y).unwrap_or(level);
                pts.push([p.x, h + 0.019, p.y]);
                colors.push([0.12, 0.055, 0.023, opacity * (1. - (h - level).abs() * 0.9).max(0.)]);
            }
            idx.extend([a, a + 1, a + 2, a, a + 2, a + 3]);
        }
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

fn water_sheet(s: &TerrainSurface, impacts: &mut Vec<Vec3>) -> Option<Mesh> {
    let mut pts = vec![];
    let mut colors = vec![];
    let mut idx = vec![];
    for (&id, &depth) in &s.flood().depth {
        let Some(quad) = water_quad(s, id) else { continue };
        let a = pts.len() as u32;
        let alpha = (0.46 + depth * 0.33).min(0.82);
        let [x, z] = grid::point(id);
        let level = s.water_height_at(x, z).unwrap();
        let fall = [(STEP, 0.), (-STEP, 0.), (0., STEP), (0., -STEP)]
            .into_iter()
            .filter_map(|(u, v)| s.water_height_at(x + u, z + v))
            .fold(level, f32::max)
            - level;
        let at = Vec3::new(x, level, z);
        if fall > 0.16 && impacts.len() < 48 && impacts.iter().all(|p| p.distance_squared(at) > 0.85) {
            impacts.push(at);
        }
        let foam = ((fall - 0.05) * 3.8).clamp(0., 1.);
        let deep = Vec3::new(0.023, 0.18, 0.21).lerp(Vec3::new(0.64, 0.91, 0.87), foam).to_array();
        for ([u, h, v], shore) in quad {
            let rgb = if shore { [0.12, 0.32, 0.24] } else { deep };
            let grain = 0.95 + 0.05 * (u * 19. + v * 13.).sin();
            pts.push([u, h, v]);
            colors.push([rgb[0] * grain, rgb[1] * grain, rgb[2] * grain, if shore { 0.035 } else { alpha }]);
        }
        // Split on the same diagonal as water_sampler. A center sample keeps
        // even a one-cell-wide stream visible while the bank fades away.
        let mid = (Vec3::from(quad[0].0) + Vec3::from(quad[2].0)) * 0.5;
        pts.push(mid.to_array());
        colors.push([deep[0], deep[1], deep[2], alpha]);
        idx.extend([a, a + 1, a + 4, a + 1, a + 2, a + 4, a + 2, a + 3, a + 4, a + 3, a, a + 4]);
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
fn replace<M: Material>(
    world: &mut World,
    e: &mut Option<Entity>,
    mesh: Option<Mesh>,
    material: impl FnOnce(&mut World) -> Handle<M>,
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
        world.spawn((Mesh3d(h), MeshMaterial3d(mat), NotShadowCaster, Transform::default(), RuntimeSceneRoot)).id(),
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
    let Some(runtime) = world.get_non_send::<BrainRuntime>() else { return };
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
    let mut impacts = vec![];
    replace(world, &mut state.banks, banks(&s), |world| {
        world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.39,
            cull_mode: None,
            ..default()
        })
    });
    if let Some(m) = world.get_resource::<materials::IslandMaterials>() {
        let mat = m.torrent.clone();
        let sheet = water_sheet(&s, &mut impacts);
        replace(world, &mut state.spray, falls::spray(&impacts), |_| mat);
        replace(world, &mut state.water, sheet, |world| {
            world.resource_mut::<Assets<ChannelWater>>().add(ChannelWater {
                base: StandardMaterial {
                    alpha_mode: AlphaMode::Blend,
                    perceptual_roughness: 0.23,
                    cull_mode: None,
                    ..default()
                },
                extension: Current { froth: 0.72 },
            })
        });
    }
    state.ready = count;
    state.surface = Some(s);
    world.insert_resource(state);
}

#[cfg(test)]
#[test]
fn soil_exposure_depends_on_cut_depth_without_changing_alpha() {
    let turf = [0.2, 0.4, 0.1, 0.75];
    assert_eq!(stratum(turf, [0., 2., 0.], 2.), turf);
    let soil = stratum(turf, [0., 1.6, 0.], 2.);
    let clay = stratum(turf, [0., 0.9, 0.], 2.);
    let stone = stratum(turf, [0., -1., 0.], 2.);
    assert!(soil[0] > soil[1] && clay[0] > soil[0] && stone[2] > clay[2]);
    assert_eq!(stone[3], turf[3]);
}
