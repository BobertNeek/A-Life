//! A top-down height buffer of the same inland triangles rendered by Bevy.
use super::*;
use bevy::mesh::VertexAttributeValues;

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

    pub(super) fn height(&self, at: Vec2) -> f32 {
        let uv = (at - self.min) / self.span;
        if uv.cmpge(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all() {
            let p = (uv * SIZE as f32).as_uvec2();
            self.pixel(p.x, p.y)
        } else {
            f32::NEG_INFINITY
        }
    }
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
