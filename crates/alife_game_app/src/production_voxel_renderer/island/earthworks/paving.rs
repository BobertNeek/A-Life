//! Continuous path surfaces. Each finish shares a tile material and a single
//! draw across the island. Painting changes coverage, never texture coordinates.
mod tiles;
use super::*;
use std::collections::{BTreeSet, HashMap};

const REPEAT: f32 = 4.48;
const SUB: i32 = 4;

pub(super) fn material(world: &mut World, index: usize) -> Handle<StandardMaterial> {
    let (pigment, relief) = tiles::fire(index);
    let mut images = world.resource_mut::<Assets<Image>>();
    let mat = StandardMaterial {
        base_color_texture: Some(images.add(pigment)),
        normal_map_texture: Some(images.add(relief)),
        perceptual_roughness: [0.71, 0.79, 0.96, 0.91][index],
        reflectance: [0.37, 0.32, 0.19, 0.24][index],
        alpha_mode: AlphaMode::Blend,
        ..default()
    };
    world.resource_mut::<Assets<StandardMaterial>>().add(mat)
}

#[derive(Default)]
struct Patch {
    vertices: HashMap<[i32; 2], u32>,
    position: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    tint: Vec<[f32; 4]>,
    triangles: Vec<u32>,
}

impl Patch {
    fn vertex(&mut self, key: [i32; 2], coverage: f32, s: &TerrainSurface) -> u32 {
        *self.vertices.entry(key).or_insert_with(|| {
            let [x, z] = key.map(|k| k as f32 * (STEP / SUB as f32));
            let rough = (x * 15.9 + z * 6.3).sin() * (z * 17.4 - x * 3.8).sin();
            let t = ((coverage + 0.105 * rough - 0.22) / 0.47).clamp(0., 1.);
            let alpha = t * t * (3. - 2. * t);
            let mottling = (x * 0.97 - z * 0.63).sin() * (z * 1.24 + x * 0.36).sin();
            let value = (0.59 + 0.41 * alpha) * (0.96 + 0.12 * mottling);
            let height = s.bed_height(x, z).unwrap_or(0.);
            self.position.push([x, height + 0.009 + alpha * 0.017, z]);
            self.tint.push([value, value, value, alpha]);
            self.uv.push([x / REPEAT, z / REPEAT]);
            (self.position.len() - 1) as u32
        })
    }

    fn finish(self) -> Option<Mesh> {
        if self.position.is_empty() {
            return None;
        }
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.position)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uv)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.tint)
            .with_inserted_indices(Indices::U32(self.triangles));
        mesh.compute_smooth_normals();
        let Attr::Float32x3(normals) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)? else { return None };
        // North is -Z. UV directions are positive X and Z on every slope.
        let tangents: Vec<_> = normals
            .iter()
            .map(|&n| Vec3::from(n).cross(Vec3::Z).normalize_or(Vec3::X).extend(-1.).to_array())
            .collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
        Some(mesh)
    }
}

pub(super) fn meshes(s: &TerrainSurface) -> [Option<Mesh>; 4] {
    let paint = &s.relief().finish;
    let mut patches: [Patch; 4] = default();
    let mut cells = BTreeSet::new();
    for &id in paint.keys() {
        let (i, j) = grid::coords(id);
        cells.extend([(i, j), (i - 1, j), (i, j - 1), (i - 1, j - 1)]);
    }
    for (x, z) in cells {
        let f = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .map(|(dx, dz)| paint.get(&grid::cell(x + dx, z + dz)).copied().unwrap_or_default());
        // Only subdivide the rim and joins. A shared coverage field closes
        // seams between finishes, even if a third brush meets at a corner.
        let step = if f.iter().all(|v| *v == f[0]) { SUB } else { 1 };
        let filled = f.map(|id| f32::from(id != 0));
        let coverage = |u: i32, v: i32| {
            let (a, b) = (u as f32 / SUB as f32, v as f32 / SUB as f32);
            (filled[0] * (1. - a) + filled[1] * a) * (1. - b) + (filled[2] * (1. - a) + filled[3] * a) * b
        };
        for j in (0..SUB).step_by(step as usize) {
            for i in (0..SUB).step_by(step as usize) {
                let uv = [(i, j), (i, j + step), (i + step, j + step), (i + step, j)];
                let density = uv.map(|(u, v)| coverage(u, v));
                if density.iter().all(|&a| a <= 0.12) {
                    continue;
                }
                let nearest = usize::from(i >= SUB / 2) + 2 * usize::from(j >= SUB / 2);
                let finish = [0, 1, 2, 3].into_iter().map(|k| f[nearest ^ k]).find(|k| *k > 0);
                let Some(p) = finish.and_then(|id| patches.get_mut(usize::from(id - 1))) else { continue };
                let [a, b, c, d] = std::array::from_fn(|k| {
                    let (u, v) = uv[k];
                    p.vertex([x * SUB + u, z * SUB + v], density[k], s)
                });
                p.triangles.extend([a, b, c, a, c, d]);
            }
        }
    }
    patches.map(Patch::finish)
}
