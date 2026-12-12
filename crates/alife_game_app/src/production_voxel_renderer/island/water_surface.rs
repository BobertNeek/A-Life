//! A top-down height buffer of the same inland triangles rendered by Bevy.
use super::*;
use bevy::mesh::VertexAttributeValues;

/// The unshaded source river omits normals. Bevy splits each triangle to
/// generate them, making our foam and reflection jump along each row.
/// Smooth across coincident positions without touching bank UVs or depth.
pub(super) fn smooth_chute_normals(mesh: &mut Mesh) {
    let (
        Some(VertexAttributeValues::Float32x3(points)),
        Some(VertexAttributeValues::Float32x3(normals)),
    ) = (
        mesh.attribute(Mesh::ATTRIBUTE_POSITION),
        mesh.attribute(Mesh::ATTRIBUTE_NORMAL),
    )
    else {
        return;
    };
    let mut sums = std::collections::HashMap::with_capacity(points.len() / 3);
    for (&point, &normal) in points.iter().zip(normals) {
        *sums.entry(point.map(f32::to_bits)).or_insert(Vec3::ZERO) += Vec3::from_array(normal);
    }
    let smooth: Vec<_> = points
        .iter()
        .zip(normals)
        .map(|(&point, &normal)| {
            sums[&point.map(f32::to_bits)]
                .try_normalize()
                .map_or(normal, |n| n.to_array())
        })
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, smooth);
}

pub(in crate::production_voxel_renderer) const SIZE: u32 = 768;

#[derive(Resource)]
pub(in crate::production_voxel_renderer) struct BakedWater {
    elevations: Vec<f32>,
    min: Vec2,
    span: Vec2,
}

impl BakedWater {
    pub(super) fn new(surface: &alife_world::TerrainSurface) -> Self {
        Self {
            elevations: vec![f32::NEG_INFINITY; (SIZE * SIZE) as usize],
            min: Vec2::new(surface.origin_x, surface.origin_z),
            span: Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32)
                * surface.spacing,
        }
    }

    pub(super) fn mesh(&mut self, mesh: &Mesh, local_to_world: &GlobalTransform) {
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return;
        };
        let vertices: Vec<_> = positions
            .iter()
            .map(|pos| {
                let at = local_to_world.transform_point(Vec3::from_array(*pos));
                let pixel = (at.xz() - self.min) / self.span * SIZE as f32;
                (pixel, at.y)
            })
            .collect();
        // Bevy expands the glTF indices when it generates missing face normals.
        let indexed = mesh.indices();
        let direct_count = if indexed.is_none() { vertices.len() } else { 0 };
        let mut indices = indexed
            .into_iter()
            .flat_map(Indices::iter)
            .chain(0..direct_count);
        while let (Some(a), Some(b), Some(c)) = (indices.next(), indices.next(), indices.next()) {
            self.triangle([vertices[a], vertices[b], vertices[c]]);
        }
    }

    fn triangle(&mut self, [(a, ay), (b, by), (c, cy)]: [(Vec2, f32); 3]) {
        let ab = b - a;
        let ac = c - a;
        let area = ab.perp_dot(ac);
        if area.abs() < 1.0e-7 {
            return;
        }
        let lo = (a.min(b).min(c) - Vec2::splat(0.5))
            .ceil()
            .max(Vec2::ZERO)
            .as_uvec2();
        let hi = (a.max(b).max(c) - Vec2::splat(0.5))
            .floor()
            .min(Vec2::splat(SIZE as f32 - 1.))
            .as_uvec2();
        for row in lo.y..=hi.y {
            for col in lo.x..=hi.x {
                let ap = Vec2::new(col as f32 + 0.5, row as f32 + 0.5) - a;
                let v = ap.perp_dot(ac) / area;
                let w = ab.perp_dot(ap) / area;
                let u = 1. - v - w;
                if u >= -0.00001 && v >= -0.00001 && w >= -0.00001 {
                    let pixel = &mut self.elevations[(row * SIZE + col) as usize];
                    *pixel = pixel.max(u * ay + v * by + w * cy);
                }
            }
        }
    }

    pub(in crate::production_voxel_renderer) fn pixel(&self, col: u32, row: u32) -> f32 {
        self.elevations[(row * SIZE + col) as usize]
    }

    pub(super) fn covered_cells(&self) -> usize {
        self.elevations
            .iter()
            .filter(|height| height.is_finite())
            .count()
    }

    pub(in crate::production_voxel_renderer) fn height(&self, at: Vec2) -> f32 {
        let uv = (at - self.min) / self.span;
        if uv.cmpge(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all() {
            let p = (uv * SIZE as f32).as_uvec2();
            self.pixel(p.x, p.y)
        } else {
            f32::NEG_INFINITY
        }
    }
}

/// Sample the projected ribbon edges in artist-authored UV space. The inset
/// envelope spans several heightfield cells, so a stepped boundary falls
/// outside the visible sheet while the water remains inside its baked mesh.
pub(super) fn feathered_waterfall_edges(mesh: &Mesh) -> Option<Image> {
    use bevy::image::ImageSampler;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

    const ROWS: usize = 256;
    const INSET_ROWS: usize = 5;
    let VertexAttributeValues::Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)? else {
        return None;
    };
    let indices: Vec<_> = mesh.indices().map_or_else(
        || (0..uv.len()).collect(),
        |indices| indices.iter().collect(),
    );
    let mut outline = [(1.0_f32, 0.0_f32); ROWS];
    for face in indices.chunks_exact(3) {
        let [a, b, c] = [uv[face[0]], uv[face[1]], uv[face[2]]];
        for ([ax, ay], [bx, by]) in [(a, b), (b, c), (c, a)] {
            let dy = by - ay;
            if dy.abs() < 1e-6 {
                continue;
            }
            let first = ((ay.min(by) * ROWS as f32 - 0.5).ceil() as usize).min(ROWS);
            let end = ((ay.max(by) * ROWS as f32 + 0.5).ceil() as usize).min(ROWS);
            for (row, (lower, upper)) in outline.iter_mut().enumerate().take(end).skip(first) {
                let t = ((row as f32 + 0.5) / ROWS as f32 - ay) / dy;
                if (0.0..=1.0).contains(&t) {
                    let x = ax + (bx - ax) * t;
                    *lower = lower.min(x);
                    *upper = upper.max(x);
                }
            }
        }
    }
    let mut inset = outline;
    for (row, borders) in inset.iter_mut().enumerate() {
        let start = row.saturating_sub(INSET_ROWS);
        let end = (row + INSET_ROWS + 1).min(ROWS);
        for &(low, high) in &outline[start..end] {
            borders.0 = borders.0.max(low);
            borders.1 = borders.1.min(high);
        }
    }
    let bytes = inset
        .iter()
        .enumerate()
        .flat_map(|(row, &(low, high))| {
            let left = inset[row.saturating_sub(2)];
            let right = inset[(row + 2).min(ROWS - 1)];
            let smooth_low = ((low * 2.0 + left.0 + right.0) * 0.25).max(outline[row].0);
            let smooth_high = ((high * 2.0 + left.1 + right.1) * 0.25).min(outline[row].1);
            let pack = |x: f32| ((x.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes();
            let [lo_h, lo_l] = pack(smooth_low);
            let [hi_h, hi_l] = pack(smooth_high);
            [lo_h, lo_l, hi_h, hi_l]
        })
        .collect();
    let mut image = Image::new(
        Extent3d {
            width: 1,
            height: ROWS as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::linear();
    Some(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_water_covers_indexed_and_expanded_triangle_footprints() {
        let terrain = alife_world::island_v2_terrain();
        let surface = terrain.surface();
        let span = (surface.width - 1) as f32 * surface.spacing;
        let edge = 10. * span / SIZE as f32;
        let offset =
            GlobalTransform::from_translation(Vec3::new(surface.origin_x, 0., surface.origin_z));
        let mut mesh = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            Default::default(),
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0., 4., 0.], [edge, 8., 0.], [0., 4., edge]],
        );
        for indexed in [false, true] {
            if indexed {
                mesh.insert_indices(Indices::U32(vec![0, 1, 2]));
            }
            let mut raster = BakedWater::new(surface);
            raster.mesh(&mesh, &offset);
            assert!((raster.pixel(2, 2) - 5.).abs() < 0.0001);
            assert_eq!(raster.pixel(8, 8), f32::NEG_INFINITY);
        }
    }
}
