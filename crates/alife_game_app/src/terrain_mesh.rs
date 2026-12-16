//! Deterministic, display-only layered terrain mesh generation.
use crate::{
    production_terrain::{ProductionTerrainSample, ProductionTerrainSampleMap, TerrainAtlasLayout, TerrainAtlasUvRect},
    terrain_materials::production_terrain_material_spec,
    Fvr03ProductionVoxelMaterialKind as M, Fvr11TerrainSurfaceRole as R,
};
use alife_world::VoxelTileCoord;
use bevy::{
    asset::RenderAssetUsages,
    mesh::Indices,
    prelude::{Color, Mesh, Vec3},
    render::render_resource::PrimitiveTopology,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct TerrainMeshLayer {
    pub role: R,
    pub material: M,
    pub mesh: Mesh,
    pub source_tile_count: usize,
}
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TerrainMeshStats {
    pub source_tiles: usize,
    pub top_quads: usize,
    pub cliff_quads: usize,
    pub transition_edges: usize,
    pub water_quads: usize,
    pub confetti_detail_quads: usize,
    pub max_vertices_per_source_tile: usize,
}
pub(crate) struct TerrainMeshBuild {
    pub layers: Vec<TerrainMeshLayer>,
    pub stats: TerrainMeshStats,
}
type BatchMap = BTreeMap<(R, M), MeshAccumulator>;

pub(crate) fn build_heightfield_meshes(surface: &alife_world::TerrainSurface) -> TerrainMeshBuild {
    let data = surface.data();
    let (mut layers, uv) = (Vec::new(), [[0., 0.], [0., 1.], [1., 1.], [1., 0.]]);
    let push = |m: &mut MeshAccumulator, pts: [[f32; 3]; 4], tile| {
        let n = (Vec3::from_array(pts[1]) - Vec3::from_array(pts[0]))
            .cross(Vec3::from_array(pts[2]) - Vec3::from_array(pts[0]))
            .normalize_or_zero()
            .to_array();
        m.push_quad(pts, [n; 4], uv, [[1.; 4]; 4], tile);
    };
    let pt = |x: usize, z: usize| {
        [
            data.origin_x + x as f32 * data.spacing,
            data.heights[z * data.width + x],
            data.origin_z + z as f32 * data.spacing,
        ]
    };
    for z0 in (0..data.depth - 1).step_by(32) {
        for x0 in (0..data.width - 1).step_by(32) {
            let mut m = MeshAccumulator::default();
            for z in z0..(z0 + 32).min(data.depth - 1) {
                for x in x0..(x0 + 32).min(data.width - 1) {
                    push(
                        &mut m,
                        [pt(x, z), pt(x, z + 1), pt(x + 1, z + 1), pt(x + 1, z)],
                        VoxelTileCoord::new(x as i32, z as i32),
                    );
                }
            }
            let (mesh, source_tile_count) = m.finish();
            layers.push(TerrainMeshLayer { role: R::Top, material: M::SafeGrass, mesh, source_tile_count });
        }
    }
    if let Some(y) = data.water_level {
        let mut m = MeshAccumulator::default();
        let (x, z, xx, zz) = (
            data.origin_x,
            data.origin_z,
            data.origin_x + (data.width - 1) as f32 * data.spacing,
            data.origin_z + (data.depth - 1) as f32 * data.spacing,
        );
        push(&mut m, [[x, y, z], [x, y, zz], [xx, y, zz], [xx, y, z]], VoxelTileCoord::new(0, 0));
        let (mesh, source_tile_count) = m.finish();
        layers.push(TerrainMeshLayer { role: R::Water, material: M::Water, mesh, source_tile_count });
    }
    if !data.obstacles.is_empty() {
        let mut m = MeshAccumulator::default();
        for (i, [x, z, xx, zz, y, yy]) in data.obstacles.iter().copied().enumerate() {
            let (a, b, c, d, e, f, g, h) =
                ([x, y, z], [x, y, zz], [xx, y, zz], [xx, y, z], [x, yy, z], [x, yy, zz], [xx, yy, zz], [xx, yy, z]);
            for face in [[e, f, g, h], [d, c, b, a], [a, b, f, e], [c, d, h, g], [b, c, g, f], [d, a, e, h]] {
                push(&mut m, face, VoxelTileCoord::new(i as i32, 0));
            }
        }
        let (mesh, source_tile_count) = m.finish();
        layers.push(TerrainMeshLayer { role: R::Cliff, material: M::Stone, mesh, source_tile_count });
    }
    let quads = (data.width - 1) * (data.depth - 1);
    TerrainMeshBuild {
        layers,
        stats: TerrainMeshStats {
            source_tiles: quads,
            top_quads: quads,
            cliff_quads: data.obstacles.len() * 6,
            transition_edges: 0,
            water_quads: usize::from(data.water_level.is_some()),
            confetti_detail_quads: 0,
            max_vertices_per_source_tile: 4,
        },
    }
}

#[derive(Default)]
struct MeshAccumulator {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
    source_tiles: BTreeSet<VoxelTileCoord>,
}
impl MeshAccumulator {
    fn push_quad(
        &mut self,
        pos: [[f32; 3]; 4],
        norm: [[f32; 3]; 4],
        uv: [[f32; 2]; 4],
        col: [[f32; 4]; 4],
        tile: VoxelTileCoord,
    ) {
        let b = self.positions.len() as u32;
        self.positions.extend(pos);
        self.normals.extend(norm);
        self.uvs.extend(uv);
        self.colors.extend(col);
        self.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        self.source_tiles.insert(tile);
    }
    fn finish(self) -> (Mesh, usize) {
        let count = self.source_tiles.len();
        let mut m = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_indices(Indices::U32(self.indices));
        m.generate_tangents().expect("FVR11 terrain mesh needs valid tangents for normal mapping");
        (m, count)
    }
}

#[derive(Debug, Clone, Copy)]
enum TerrainEdge {
    North,
    East,
    South,
    West,
}
impl TerrainEdge {
    const ALL: [Self; 4] = [Self::North, Self::East, Self::South, Self::West];
    const fn offset(self, s: i32) -> (i32, i32) {
        match self {
            Self::North => (0, -s),
            Self::East => (s, 0),
            Self::South => (0, s),
            Self::West => (-s, 0),
        }
    }
    const fn opposite(self) -> Self {
        match self {
            Self::North => Self::South,
            Self::East => Self::West,
            Self::South => Self::North,
            Self::West => Self::East,
        }
    }
}

pub(crate) fn build_production_terrain_meshes(
    samples: &ProductionTerrainSampleMap,
    tile_stride: f32,
    atlas: TerrainAtlasLayout,
) -> TerrainMeshBuild {
    assert!(tile_stride > 0.0);
    let step = tile_stride.round().max(1.0) as i32;
    let surfaces: BTreeMap<_, _> = samples.iter().map(|(t, s)| (*t, smoothed_corners(samples, s, step))).collect();
    let (mut batches, mut verts) = (BatchMap::new(), BTreeMap::<VoxelTileCoord, usize>::new());
    let mut stats = TerrainMeshStats {
        source_tiles: samples.len(),
        top_quads: 0,
        cliff_quads: 0,
        transition_edges: 0,
        water_quads: 0,
        confetti_detail_quads: 0,
        max_vertices_per_source_tile: 0,
    };
    for s in samples.values() {
        append_top_surface(&mut batches, samples, s, surfaces[&s.tile], tile_stride, atlas, &mut verts);
        if s.material == M::Water {
            stats.water_quads += 1;
        } else {
            stats.top_quads += 1;
        }
    }
    for s in samples.values() {
        for edge in [TerrainEdge::East, TerrainEdge::South] {
            let (dx, dz) = edge.offset(step);
            let Some(nb) = samples.get(&VoxelTileCoord::new(s.tile.x + dx, s.tile.z + dz)) else { continue };
            if (s.material == M::Water) == (nb.material == M::Water) {
                continue;
            }
            if (display_h(s) - display_h(nb)).abs() >= 0.08 {
                let (hi, hs, e, lo) = if display_h(s) >= display_h(nb) {
                    (s, surfaces[&s.tile], edge, nb)
                } else {
                    (nb, surfaces[&nb.tile], edge.opposite(), s)
                };
                let mat = if s.material == M::Water {
                    nb.material
                } else if nb.material == M::Water {
                    s.material
                } else {
                    hi.material
                };
                append_cliff_quad(&mut batches, hi, hs, e, display_h(lo), mat, tile_stride, atlas, &mut verts);
                stats.cliff_quads += 1;
            }
            append_transition_strip(&mut batches, s, nb, edge, tile_stride, atlas, &mut verts);
            stats.transition_edges += 1;
        }
    }
    for s in samples.values() {
        for edge in TerrainEdge::ALL {
            let (dx, dz) = edge.offset(step);
            if !samples.contains_key(&VoxelTileCoord::new(s.tile.x + dx, s.tile.z + dz)) {
                append_cliff_quad(
                    &mut batches,
                    s,
                    surfaces[&s.tile],
                    edge,
                    0.0,
                    s.material,
                    tile_stride,
                    atlas,
                    &mut verts,
                );
                stats.cliff_quads += 1;
            }
        }
    }
    stats.max_vertices_per_source_tile = verts.values().copied().max().unwrap_or_default();
    let layers = batches
        .into_iter()
        .map(|((role, material), b)| {
            let (mesh, source_tile_count) = b.finish();
            TerrainMeshLayer { role, material, mesh, source_tile_count }
        })
        .collect();
    TerrainMeshBuild { layers, stats }
}

fn append_top_surface(
    batches: &mut BatchMap,
    samples: &ProductionTerrainSampleMap,
    s: &ProductionTerrainSample,
    c: [f32; 4],
    stride: f32,
    atlas: TerrainAtlasLayout,
    verts: &mut BTreeMap<VoxelTileCoord, usize>,
) {
    let half = stride * 0.5;
    if s.material == M::Water {
        let h = display_h(s);
        let pos = [
            [s.center_x - half, h, s.center_z - half],
            [s.center_x - half, h, s.center_z + half],
            [s.center_x + half, h, s.center_z + half],
            [s.center_x + half, h, s.center_z - half],
        ];
        let r = atlas.slot_rect(production_terrain_material_spec(s.material).atlas_slot(R::Water));
        batches.entry((R::Water, s.material)).or_default().push_quad(
            pos,
            [[0., 1., 0.]; 4],
            rect_uvs(r),
            terrain_vertex_colors(s.material, R::Water, pos),
            s.tile,
        );
    } else {
        let st = stride.max(f32::EPSILON);
        let uvs = [(0., 0.), (0., 1.), (1., 1.), (1., 0.)];
        let pos = uvs.map(|(u, v)| {
            let (x, z) = (s.center_x - half + stride * u, s.center_z - half + stride * v);
            let base = c[0] * (1. - u) * (1. - v) + c[1] * (1. - u) * v + c[2] * u * v + c[3] * u * (1. - v);
            [
                x,
                base + (x * 1.73 + z * 0.61).sin() * 0.050
                    + (x * 0.47 - z * 1.37).cos() * 0.032
                    + ((x + z) * 2.11).sin() * 0.014,
                z,
            ]
        });
        let norm = uvs.map(|(u, v)| {
            let (x, z) = (s.center_x - st * 0.5 + st * u, s.center_z - st * 0.5 + st * v);
            let (bdx, bdz) = (
                ((c[3] - c[0]) * (1. - v) + (c[2] - c[1]) * v) / st,
                ((c[1] - c[0]) * (1. - u) + (c[2] - c[3]) * u) / st,
            );
            let (pa, pb, pc) = (x * 1.73 + z * 0.61, x * 0.47 - z * 1.37, (x + z) * 2.11);
            let (ndx, ndz) = (
                pa.cos() * 0.0865 - pb.sin() * 0.01504 + pc.cos() * 0.02954,
                pa.cos() * 0.0305 + pb.sin() * 0.04384 + pc.cos() * 0.02954,
            );
            Vec3::new(-(bdx + ndx), 1., -(bdz + ndz)).normalize().to_array()
        });
        batches.entry((R::Top, s.material)).or_default().push_quad(
            pos,
            norm,
            pos.map(|p| [p[0] / 6., p[2] / 6.]),
            blended_ground_colors(samples, s, stride, pos),
            s.tile,
        );
    }
    *verts.entry(s.tile).or_default() += 4;
}

#[allow(clippy::too_many_arguments)]
fn append_cliff_quad(
    batches: &mut BatchMap,
    s: &ProductionTerrainSample,
    c: [f32; 4],
    edge: TerrainEdge,
    bot: f32,
    mat: M,
    stride: f32,
    atlas: TerrainAtlasLayout,
    verts: &mut BTreeMap<VoxelTileCoord, usize>,
) {
    let h = stride * 0.5;
    let pts = [
        [s.center_x - h, c[0], s.center_z - h],
        [s.center_x - h, c[1], s.center_z + h],
        [s.center_x + h, c[2], s.center_z + h],
        [s.center_x + h, c[3], s.center_z - h],
    ];
    let (a, b, n) = match edge {
        TerrainEdge::North => (pts[3], pts[0], [0., 0., -1.]),
        TerrainEdge::East => (pts[2], pts[3], [1., 0., 0.]),
        TerrainEdge::South => (pts[1], pts[2], [0., 0., 1.]),
        TerrainEdge::West => (pts[0], pts[1], [-1., 0., 0.]),
    };
    let pos = [[a[0], bot, a[2]], [b[0], bot, b[2]], b, a];
    let r = atlas.slot_rect(production_terrain_material_spec(mat).atlas_slot(R::Cliff));
    batches.entry((R::Cliff, mat)).or_default().push_quad(
        pos,
        [n; 4],
        rect_uvs(r),
        terrain_vertex_colors(mat, R::Cliff, pos),
        s.tile,
    );
    *verts.entry(s.tile).or_default() += 4;
}

#[allow(clippy::too_many_arguments)]
fn append_transition_strip(
    batches: &mut BatchMap,
    a: &ProductionTerrainSample,
    b: &ProductionTerrainSample,
    edge: TerrainEdge,
    stride: f32,
    atlas: TerrainAtlasLayout,
    verts: &mut BTreeMap<VoxelTileCoord, usize>,
) {
    let pref = [M::Water, M::Hazard, M::Decay, M::Soil, M::Resource, M::SafeGrass, M::Sand, M::Stone]
        .into_iter()
        .find(|&p| a.material == p || b.material == p)
        .unwrap_or(a.material);
    let mat = if pref == M::Water { M::Soil } else { pref };
    let (owner, half) = (if a.material == mat { a } else { b }, stride * 0.5);
    let mut hash = (a.tile.x as u32).wrapping_mul(0x9e37_79b9)
        ^ (a.tile.z as u32).wrapping_mul(0x85eb_ca6b)
        ^ (b.tile.x as u32).rotate_left(11)
        ^ (b.tile.z as u32).rotate_left(23);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7feb_352d) ^ (hash >> 15);
    let wmul =
        if matches!((a.material, b.material), (M::Hazard, M::Decay) | (M::Decay, M::Hazard)) { 1.65 } else { 1.0 };
    let y = if a.material == M::Water {
        display_h(a)
    } else if b.material == M::Water {
        display_h(b)
    } else {
        display_h(a).max(display_h(b))
    } - 0.012;
    let r = atlas.slot_rect(production_terrain_material_spec(mat).atlas_slot(R::Transition));
    let ctrl = |pt: usize| {
        let bits = hash.rotate_left((pt as u32 * 7) % 31);
        (
            (f32::from((bits & 0x0f) as u8) / 15. - 0.5) * stride * 0.05,
            stride * (0.07 + f32::from(((bits >> 4) & 0x07) as u8) * 0.0035) * wmul,
        )
    };
    for seg in 0..3 {
        let (s0, s1, (oa, wa), (ob, wb)) =
            (-half + stride * seg as f32 / 3., -half + stride * (seg + 1) as f32 / 3., ctrl(seg), ctrl(seg + 1));
        let pos = match edge {
            TerrainEdge::East => {
                let x = a.center_x + half;
                [
                    [x + oa - wa, y, a.center_z + s0],
                    [x + ob - wb, y, a.center_z + s1],
                    [x + ob + wb, y, a.center_z + s1],
                    [x + oa + wa, y, a.center_z + s0],
                ]
            }
            TerrainEdge::South => {
                let z = a.center_z + half;
                [
                    [a.center_x + s0, y, z + oa - wa],
                    [a.center_x + s0, y, z + oa + wa],
                    [a.center_x + s1, y, z + ob + wb],
                    [a.center_x + s1, y, z + ob - wb],
                ]
            }
            _ => unreachable!(),
        };
        let (v0, v1) = (
            r.min[1] + (r.max[1] - r.min[1]) * seg as f32 / 3.,
            r.min[1] + (r.max[1] - r.min[1]) * (seg + 1) as f32 / 3.,
        );
        batches.entry((R::Transition, mat)).or_default().push_quad(
            pos,
            [[0., 1., 0.]; 4],
            [[r.min[0], v0], [r.min[0], v1], [r.max[0], v1], [r.max[0], v0]],
            terrain_vertex_colors(mat, R::Transition, pos),
            owner.tile,
        );
        *verts.entry(owner.tile).or_default() += 4;
    }
}

fn smoothed_corners(samples: &ProductionTerrainSampleMap, s: &ProductionTerrainSample, step: i32) -> [f32; 4] {
    if s.material == M::Water {
        return [display_h(s); 4];
    }
    [(-1, -1), (-1, 1), (1, 1), (1, -1)].map(|(sx, sz)| {
        let (mut sum, mut n) = (0.0, 0.0_f32);
        for (dx, dz) in [(0, 0), (sx * step, 0), (0, sz * step), (sx * step, sz * step)] {
            if let Some(nb) =
                samples.get(&VoxelTileCoord::new(s.tile.x + dx, s.tile.z + dz)).filter(|nb| nb.material != M::Water)
            {
                sum += nb.height;
                n += 1.0;
            }
        }
        if n > 0.0 {
            sum / n
        } else {
            s.height
        }
    })
}

fn rect_uvs(r: TerrainAtlasUvRect) -> [[f32; 2]; 4] {
    [[r.min[0], r.min[1]], [r.min[0], r.max[1]], [r.max[0], r.max[1]], [r.max[0], r.min[1]]]
}
fn display_h(s: &ProductionTerrainSample) -> f32 {
    s.height + if s.material == M::Water { 0.035 } else { 0.0 }
}

fn blended_ground_colors(
    samples: &ProductionTerrainSampleMap,
    s: &ProductionTerrainSample,
    stride: f32,
    pos: [[f32; 3]; 4],
) -> [[f32; 4]; 4] {
    let (step, signs) = (stride.round().max(1.0) as i32, [(-1, -1), (-1, 1), (1, 1), (1, -1)]);
    std::array::from_fn(|corner| {
        let ((x, z), mut col, mut n) = (signs[corner], Vec3::ZERO, 0.0_f32);
        for (dx, dz) in [(0, 0), (x * step, 0), (0, z * step), (x * step, z * step)] {
            if let Some(nb) =
                samples.get(&VoxelTileCoord::new(s.tile.x + dx, s.tile.z + dz)).filter(|n| n.material != M::Water)
            {
                let t = production_terrain_material_spec(nb.material).base_tint;
                let lin = Color::srgb(t[0], t[1], t[2]).to_linear();
                col += Vec3::new(lin.red, lin.green, lin.blue);
                n += 1.0;
            }
        }
        let p = pos[corner];
        let c = col / n.max(1.0) * (1.0 + (p[0] * 0.19).sin() * 0.045 + (p[2] * 0.17).cos() * 0.035);
        [c.x, c.y, c.z, 1.0]
    })
}

fn terrain_vertex_colors(mat: M, role: R, pos: [[f32; 3]; 4]) -> [[f32; 4]; 4] {
    let base = match mat {
        M::SafeGrass => [0.94, 1., 0.88],
        M::Soil => [1., 0.96, 0.87],
        M::Resource => [0.94, 1., 0.82],
        M::Hazard => [1., 0.91, 0.94],
        M::Decay => [0.96, 0.88, 0.78],
        M::Stone => [0.95, 0.98, 0.90],
        M::Water => [0.88, 1., 1.],
        M::Sand => [1., 0.96, 0.84],
        _ => [1.; 3],
    };
    let shade = match role {
        R::Top => 1.0,
        R::Cliff => 0.72,
        R::Transition => 0.97,
        R::Water => 0.96,
    };
    pos.map(|p| {
        let f = shade
            * (0.99
                + (p[0] * 0.19).sin() * 0.032
                + (p[2] * 0.17).cos() * 0.026
                + ((p[0] + p[2]) * 0.083).sin() * 0.018)
                .clamp(0.92, 1.06);
        [(base[0] * f).clamp(0., 1.), (base[1] * f).clamp(0., 1.), (base[2] * f).clamp(0., 1.), 1.]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_map() -> ProductionTerrainSampleMap {
        [
            (0, 0, M::SafeGrass, 1.),
            (1, 0, M::Soil, 1.),
            (2, 0, M::Stone, 1.5),
            (0, 1, M::SafeGrass, 1.),
            (1, 1, M::Water, 0.7),
            (2, 1, M::Stone, 1.5),
            (0, 2, M::Resource, 1.),
            (1, 2, M::Hazard, 0.75),
            (2, 2, M::Sand, 0.75),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (x, z, m, h))| {
            let tile = VoxelTileCoord::new(x, z);
            (
                tile,
                ProductionTerrainSample {
                    tile,
                    material: m,
                    center_x: x as f32 + 0.5,
                    center_z: z as f32 + 0.5,
                    height: h,
                    resource_bias: usize::from(m == M::Resource) as f32,
                    hazard_pressure: usize::from(m == M::Hazard) as f32,
                    visual_bucket: i as u8 % 5,
                },
            )
        })
        .collect()
    }

    #[test]
    fn heightfield_triangles_and_hillside_edges_match_seamlessly() {
        let surf = alife_world::TerrainSurface::from_data(alife_world::TerrainData {
            width: 2,
            depth: 2,
            origin_x: 1000.,
            origin_z: 2000.,
            spacing: 1.,
            heights: vec![1., 3., 5., 11.],
            obstacles: vec![],
            water_level: None,
        })
        .unwrap();
        let build = build_heightfield_meshes(&surf);
        let bevy::mesh::VertexAttributeValues::Float32x3(p) =
            build.layers[0].mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!()
        };
        assert_eq!(build.layers[0].mesh.indices().unwrap().iter().collect::<Vec<_>>(), vec![0, 1, 2, 0, 2, 3]);
        for (u, v) in [(0.75, 0.25), (0.25, 0.75)] {
            let y = if v >= u {
                p[0][1] * (1. - v) + p[1][1] * (v - u) + p[2][1] * u
            } else {
                p[0][1] * (1. - u) + p[2][1] * v + p[3][1] * (u - v)
            };
            assert_eq!(Some(y), surf.height(1000. + u, 2000. + v));
        }
        let mut samples = sample_map();
        let (l, r) = (VoxelTileCoord::new(0, 0), VoxelTileCoord::new(1, 0));
        (samples.get_mut(&l).unwrap().height, samples.get_mut(&r).unwrap().height) = (1., 2.);
        let (a, b) = (smoothed_corners(&samples, &samples[&l], 1), smoothed_corners(&samples, &samples[&r], 1));
        assert_eq!((a[3], a[2]), (b[0], b[1]));
    }

    #[test]
    fn layered_mesh_build_is_deterministic_complete_and_pbr_ready() {
        let samples = sample_map();
        let (first, second) = (
            build_production_terrain_meshes(&samples, 1.0, TerrainAtlasLayout::PRODUCTION),
            build_production_terrain_meshes(&samples, 1.0, TerrainAtlasLayout::PRODUCTION),
        );
        let receipts = |b: &TerrainMeshBuild| {
            b.layers.iter().map(|l| (l.role, l.material, l.source_tile_count)).collect::<Vec<_>>()
        };
        assert!(first.stats == second.stats && receipts(&first) == receipts(&second));
        for role in [R::Top, R::Cliff, R::Transition, R::Water] {
            assert!(first.layers.iter().any(|l| l.role == role));
        }
        assert!(
            first.stats.confetti_detail_quads == 0
                && first.stats.transition_edges > 0
                && first.stats.max_vertices_per_source_tile <= 128
        );
        for l in &first.layers {
            for attr in [
                Mesh::ATTRIBUTE_POSITION,
                Mesh::ATTRIBUTE_NORMAL,
                Mesh::ATTRIBUTE_UV_0,
                Mesh::ATTRIBUTE_TANGENT,
                Mesh::ATTRIBUTE_COLOR,
            ] {
                assert!(l.mesh.attribute(attr).is_some());
            }
        }
    }
}
