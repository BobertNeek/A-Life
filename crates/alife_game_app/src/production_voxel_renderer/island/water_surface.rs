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

// The map samples pixel centres, but a moving otter and the stones along a
// bank need the height at their actual position. Index the same projected
// triangles in coarse tiles so point queries only visit the local reach.
const TILES: u32 = 64;
// About one f32 step at the far end of the island, in metres.
const EDGE_EPSILON: f32 = 0.000032;

fn tile(pixel: Vec2) -> UVec2 {
    (pixel / (SIZE / TILES) as f32)
        .as_uvec2()
        .min(UVec2::splat(TILES - 1))
}

#[derive(Clone, Copy)]
struct WaterFace {
    a: Vec2,
    ab: Vec2,
    ac: Vec2,
    min_areas: Vec3,
    heights: Vec3,
}

impl WaterFace {
    fn height(&self, point: Vec2) -> Option<f32> {
        let ap = point - self.a;
        // Evaluate each edge directly. Subtracting the other two weights
        // from one loses the short edge on thin estuary triangles.
        let u = (self.ac - self.ab).perp_dot(ap - self.ab);
        let v = ap.perp_dot(self.ac);
        let w = self.ab.perp_dot(ap);
        let weights = Vec3::new(u, v, w);
        if !weights.cmpge(self.min_areas).all() {
            return None;
        }
        // Round a borderline hit onto the edge, never beyond the sheet.
        let weights = weights.max(Vec3::ZERO);
        Some(weights.dot(self.heights) / weights.element_sum())
    }
}

#[derive(Resource)]
pub(in crate::production_voxel_renderer) struct BakedWater {
    elevations: Vec<f32>,
    tiles: Vec<Vec<WaterFace>>,
    min: Vec2,
    span: Vec2,
    pub(super) contact_image: Handle<Image>,
    pub(super) contact_uv: Vec4,
}

impl BakedWater {
    pub(super) fn new(surface: &alife_world::TerrainSurface) -> Self {
        Self {
            elevations: vec![f32::NEG_INFINITY; (SIZE * SIZE) as usize],
            tiles: vec![Vec::new(); (TILES * TILES) as usize],
            min: Vec2::new(surface.origin_x, surface.origin_z),
            span: Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32)
                * surface.spacing,
            contact_image: default(),
            contact_uv: Vec4::ZERO,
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
                (at.xz(), at.y)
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
        // Test contacts in world space. Projecting a narrow bank onto the
        // map first loses enough precision to reject its own edge midpoint.
        let ab = b - a;
        let ac = c - a;
        let area = ab.perp_dot(ac);
        if !area.is_finite() || area.abs() < 1.0e-7 {
            return;
        }
        // Use a consistent winding and convert distance to signed edge area.
        let face = {
            let (ab, ac, by, cy) = if area > 0. {
                (ab, ac, by, cy)
            } else {
                (ac, ab, cy, by)
            };
            let lengths = Vec3::new((b - c).length(), ac.length(), ab.length());
            WaterFace {
                a,
                ab,
                ac,
                min_areas: lengths * -EDGE_EPSILON,
                heights: Vec3::new(ay, by, cy),
            }
        };
        let [a, b, c] = [a, b, c].map(|p| (p - self.min) / self.span * SIZE as f32);
        let min = a.min(b).min(c);
        let max = a.max(b).max(c);
        let pad = Vec2::splat(EDGE_EPSILON) / self.span * SIZE as f32;
        let first = tile(min - pad);
        let last = tile(max + pad);
        for row in first.y..=last.y {
            for col in first.x..=last.x {
                self.tiles[(row * TILES + col) as usize].push(face);
            }
        }
        // Retain the original map raster and pixel-centre coverage.
        let ab = b - a;
        let ac = c - a;
        let area = ab.perp_dot(ac);
        if area.abs() < 1.0e-7 {
            return;
        }
        let lo = (min - Vec2::splat(0.5)).ceil().max(Vec2::ZERO).as_uvec2();
        let hi = (max - Vec2::splat(0.5))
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

    pub(in crate::production_voxel_renderer) fn map_elevations(&self) -> &[f32] {
        &self.elevations
    }

    pub(in crate::production_voxel_renderer) fn pixel(&self, col: u32, row: u32) -> f32 {
        self.elevations[(row * SIZE + col) as usize]
    }

    // One texel between four original pixel centres. Keep the lowest wet
    // corner and reject steep drops so a lip cannot shadow the bank below it.
    pub(super) fn bake_contacts(&mut self, images: &mut Assets<Image>) {
        use bevy::image::ImageSampler;
        use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

        let mut first = UVec2::splat(SIZE);
        let mut last = UVec2::ZERO;
        for (index, level) in self.elevations.iter().enumerate() {
            if level.is_finite() {
                let pixel = UVec2::new(index as u32 % SIZE, index as u32 / SIZE);
                first = first.min(pixel);
                last = last.max(pixel);
            }
        }
        // Leave a dry border around the cropped texture for bilinear filtering.
        first = first.saturating_sub(UVec2::ONE);
        let end = (last + UVec2::ONE).min(UVec2::splat(SIZE - 1));
        if first.cmpge(end).any() {
            return;
        }
        let size = end - first;
        let mut data = Vec::with_capacity((size.x * size.y * 4) as usize);
        for z in first.y..end.y {
            for x in first.x..end.x {
                let h = Vec4::new(
                    self.pixel(x, z),
                    self.pixel(x + 1, z),
                    self.pixel(x, z + 1),
                    self.pixel(x + 1, z + 1),
                );
                let lo = h.min_element();
                if lo > 0. && lo < 256. && h.max_element() <= lo + 0.5 {
                    // Height in 1/256 m, premultiplied by coverage in blue.
                    let [hi, frac] = ((lo * 256.) as u16).to_be_bytes();
                    data.extend_from_slice(&[hi, frac, 255, 0]);
                } else {
                    data.extend_from_slice(&[0; 4]);
                }
            }
        }
        let mut image = Image::new(
            Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba8Unorm,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = ImageSampler::linear();
        let step = self.span / SIZE as f32;
        let origin = self.min + (first.as_vec2() + 0.5) * step;
        let scale = (size.as_vec2() * step).recip();
        self.contact_uv = Vec4::new(origin.x, origin.y, scale.x, scale.y);
        self.contact_image = images.add(image);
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
            let point = uv * SIZE as f32;
            let t = tile(point);
            self.tiles[(t.y * TILES + t.x) as usize]
                .iter()
                .filter_map(|face| face.height(at))
                .fold(f32::NEG_INFINITY, f32::max)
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
            let at = |x, z| raster.height(raster.min + Vec2::new(x, z) * (edge / 10.));
            // Crossing a pixel edge must not step the swimmer up the slope.
            assert!((at(2.99, 2.) - 5.196).abs() < 0.0001);
            assert!((at(3.01, 2.) - 5.204).abs() < 0.0001);
            // Both positions share a pixel, but only one is over water.
            assert!(at(4.1, 5.2).is_finite());
            assert_eq!(at(4.8, 5.4), f32::NEG_INFINITY);
        }
    }

    #[test]
    fn narrow_shallows_cross_tile_edges_and_keep_the_upper_sheet() {
        let terrain = alife_world::island_v2_terrain();
        let mut water = BakedWater::new(terrain.surface());
        let edge = (SIZE / TILES) as f32;
        // The sliver is narrower than one raster pixel on either side.
        let world = |x, z| water.min + Vec2::new(x, z) * water.span / SIZE as f32;
        let a = world(edge - 0.25, 2.);
        let b = world(edge + 0.25, 2.);
        let c = world(edge, 4.);
        // Crossing slopes swap which sheet is on top at the tile boundary.
        water.triangle([(a, 6.), (b, 4.), (c, 5.)]);
        water.triangle([(a, 4.), (b, 6.), (c, 5.)]);
        assert_eq!(water.covered_cells(), 0);
        for dx in [-0.1, 0.1] {
            let at = water.min + Vec2::new(edge + dx, 2.5) * water.span / SIZE as f32;
            assert!((water.height(at) - 5.4).abs() < 0.0001);
        }
    }

    #[test]
    fn channel_edge_includes_its_midpoint_but_not_the_dry_bank() {
        let terrain = alife_world::island_v2_terrain();
        // This lake outlet face lost its BC midpoint in map coordinates.
        let a = Vec3::new(39.375, 17.843304, 2.8125);
        let b = Vec3::new(41.209072, 17.74112, 4.646571);
        let c = Vec3::new(40.095287, 17.843304, 2.8125);
        let mid = (b + c) * 0.5;
        let dry = mid.xz() + (mid - a).xz().normalize() * 0.002;
        for vertices in [[a, b, c], [c, b, a]] {
            let mut water = BakedWater::new(terrain.surface());
            water.triangle(vertices.map(|v| (v.xz(), v.y)));
            assert!((water.height(mid.xz()) - mid.y).abs() < 0.00001);
            assert_eq!(water.height(dry), f32::NEG_INFINITY);
        }
    }

    #[test]
    fn estuary_preserves_signed_heights_and_leaves_sea_fallback_to_callers() {
        let terrain = alife_world::island_v2_terrain();
        let mut water = BakedWater::new(terrain.surface());
        let a = Vec2::new(78.75, 315.);
        let b = Vec2::new(81.5625, 317.63684);
        let c = Vec2::new(81.5625, 315.);
        water.triangle([(a, 0.115), (b, -0.4399493), (c, 0.115)]);
        water.triangle([(a, 12.), (b, 12.), (b, 12.)]);
        assert!((water.height(a) - 0.115).abs() < 0.00001);
        let mouth = water.height((a + b + c) / 3.);
        assert!((mouth + 0.0699831).abs() < 0.00001);
        assert_eq!(mouth.max(0.), 0.);
        // This 29 mm closing edge is almost 4 m from the opposite vertex.
        let b = Vec2::new(312.15598, 129.375);
        let c = Vec2::new(312.15857, 129.34605);
        water.triangle([
            (Vec2::new(309.375, 126.5625), 0.10625),
            (b, -0.8407505),
            (c, -0.8411805),
        ]);
        assert!((water.height((b + c) * 0.5) + 0.8409655).abs() < 0.00001);
        for point in [Vec2::ZERO, water.min - Vec2::ONE, water.min + water.span] {
            assert_eq!(water.height(point), f32::NEG_INFINITY);
        }
    }
}

#[cfg(test)]
mod contact_tests {
    use super::*;
    use bevy::image::ImageSampler;
    use bevy::render::render_resource::TextureFormat;

    fn raster() -> BakedWater {
        let mut water = BakedWater::new(alife_world::island_v2_terrain().surface());
        // Asymmetric bounds catch swapped axes and assumptions about the map origin.
        water.min = Vec2::new(-79., 15.);
        water.span = Vec2::new(1.5, 2.25) * SIZE as f32;
        water
    }

    fn bake(water: &mut BakedWater) -> Image {
        let mut images = Assets::<Image>::default();
        water.bake_contacts(&mut images);
        images.remove(water.contact_image.id()).unwrap()
    }

    fn texel(image: &Image, x: u32, z: u32) -> Vec3 {
        let i = ((z * image.width() + x) * 4) as usize;
        let bytes = image.data.as_ref().unwrap();
        Vec3::new(bytes[i] as f32, bytes[i + 1] as f32, bytes[i + 2] as f32) / 255.
    }

    // CPU reference for the two channels and premultiplied coverage in island_light.
    fn level(rgb: Vec3) -> f32 {
        (rgb.x * 255. + rgb.y * (255. / 256.)) / rgb.z.max(0.0001)
    }

    #[test]
    fn contacts_align_across_tile_and_height_byte_seams() {
        let mut water = raster();
        let x = SIZE / TILES - 1;
        let z = 29;
        for (row, heights) in [[19.999, 20., 20.25], [20.25; 3]].into_iter().enumerate() {
            let start = ((z + row as u32) * SIZE + x) as usize;
            water.elevations[start..start + 3].copy_from_slice(&heights);
        }
        let image = bake(&mut water);
        assert_eq!(image.texture_descriptor.format, TextureFormat::Rgba8Unorm);
        assert_eq!(image.sampler, ImageSampler::linear());
        assert_eq!((image.width(), image.height()), (4, 3));
        let map = water.contact_uv;
        for col in 1..=2 {
            // A texel between two cells lands on their shared edge in world space.
            let edge = Vec2::new((x + col) as f32, (z + 1) as f32);
            let world = water.min + edge * water.span / SIZE as f32;
            let uv = (world - map.xy()) * map.zw();
            let pixel = uv * Vec2::new(4., 3.) - 0.5;
            assert!(pixel.distance(Vec2::new(col as f32, 1.)) < 0.0001);
        }
        let a = texel(&image, 1, 1);
        let b = texel(&image, 2, 1);
        assert_eq!(a * 255., Vec3::new(19., 255., 255.));
        assert_eq!(b * 255., Vec3::new(20., 0., 255.));
        assert!((level(a.lerp(b, 0.5)) - (20. - 1. / 512.)).abs() < 0.00001);
    }

    #[test]
    fn contacts_filter_to_dry_without_sinking_the_waterline() {
        let mut water = raster();
        for z in 31..=32 {
            let i = (z * SIZE + 73) as usize;
            water.elevations[i..i + 2].fill(29.75);
        }
        let image = bake(&mut water);
        assert_eq!((image.width(), image.height()), (3, 3));
        let wet = texel(&image, 1, 1);
        for (x, z) in [(0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (2, 2)] {
            let dry = texel(&image, x, z);
            assert_eq!(dry, Vec3::ZERO);
            for weight in [0.5, 0.75, 0.875, 1.] {
                let sample = dry.lerp(wet, weight);
                assert_eq!(sample.z, weight);
                assert!((level(sample) - 29.75).abs() < 0.00001);
            }
        }
        // The proposed shader ramps through the last quarter of the border.
        let fade = |rgb: Vec3, y: f32| {
            use super::super::atmosphere::smooth;
            0.96 * smooth(0.75, 1., rgb.z) * smooth(0.06, 0.28, level(rgb) - y)
        };
        assert_eq!(fade(wet * 0.75, 29.45), 0.);
        assert_eq!(fade(wet * 0.875, 29.70), 0.);
        assert!((fade(wet * 0.875, 29.45) - 0.48).abs() < 0.00001);
        assert_eq!(fade(wet, 29.45), 0.96);
        // FallbackImageZero supplies all-zero channels until the texture is ready.
        assert_eq!(level(Vec3::ZERO), 0.);
        assert_eq!(fade(Vec3::ZERO, 0.01), 0.);
    }

    #[test]
    fn contacts_clip_map_edges_and_reject_dry_corners_and_steep_drops() {
        let mut water = raster();
        let base = ((SIZE - 2) * SIZE) as usize;
        for (corners, expected) in [
            ([12., 12.5, 12.25, 12.125], 12.),
            ([12., 12., 12., 12.501], 0.),
            ([12., 12., f32::NEG_INFINITY, 12.], 0.),
            ([0.; 4], 0.),
            ([-0.25; 4], 0.),
            ([256.; 4], 0.),
        ] {
            water.elevations[base..base + 2].copy_from_slice(&corners[..2]);
            water.elevations[base + SIZE as usize..base + SIZE as usize + 2]
                .copy_from_slice(&corners[2..]);
            let image = bake(&mut water);
            assert_eq!((image.width(), image.height()), (2, 2));
            let sample = texel(&image, 0, 1);
            assert_eq!(sample.z, if expected > 0. { 1. } else { 0. });
            assert!((level(sample) - expected).abs() < 0.00001);
            let map = water.contact_uv;
            let lo = (water.min - map.xy()) * map.zw();
            let hi = (water.min + water.span - map.xy()) * map.zw();
            assert!(lo.x < 0. && hi.y > 1.);
        }
    }
}
