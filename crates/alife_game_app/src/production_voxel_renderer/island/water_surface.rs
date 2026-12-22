//! A top-down height buffer of the same inland triangles rendered by Bevy.
use super::*;
use bevy::image::ImageSampler;
use bevy::mesh::VertexAttributeValues;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

pub(super) fn smooth_chute_normals(mesh: &mut Mesh) {
    let (Some(VertexAttributeValues::Float32x3(pts)), Some(VertexAttributeValues::Float32x3(norms))) =
        (mesh.attribute(Mesh::ATTRIBUTE_POSITION), mesh.attribute(Mesh::ATTRIBUTE_NORMAL))
    else {
        return;
    };
    let mut sums = std::collections::HashMap::with_capacity(pts.len() / 3);
    for (&p, &n) in pts.iter().zip(norms) {
        *sums.entry(p.map(f32::to_bits)).or_insert(Vec3::ZERO) += Vec3::from_array(n);
    }
    let smooth: Vec<_> = pts
        .iter()
        .zip(norms)
        .map(|(&p, &n)| sums[&p.map(f32::to_bits)].try_normalize().map_or(n, |v| v.to_array()))
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, smooth);
}

pub(in crate::production_voxel_renderer) const SIZE: u32 = 768;
const TILES: u32 = 64;
const EDGE_EPSILON: f32 = 0.000032;

fn tile(pixel: Vec2) -> UVec2 {
    (pixel / (SIZE / TILES) as f32).as_uvec2().min(UVec2::splat(TILES - 1))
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
    fn height(&self, pt: Vec2) -> Option<f32> {
        let ap = pt - self.a;
        let w = Vec3::new((self.ac - self.ab).perp_dot(ap - self.ab), ap.perp_dot(self.ac), self.ab.perp_dot(ap));
        if !w.cmpge(self.min_areas).all() {
            return None;
        }
        let w = w.max(Vec3::ZERO);
        Some(w.dot(self.heights) / w.element_sum())
    }
}

#[derive(Resource)]
pub(in crate::production_voxel_renderer) struct BakedWater {
    pub(super) edited: Option<std::sync::Arc<alife_world::TerrainSurface>>,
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
            edited: None,
            elevations: vec![f32::NEG_INFINITY; (SIZE * SIZE) as usize],
            tiles: vec![Vec::new(); (TILES * TILES) as usize],
            min: Vec2::new(surface.origin_x, surface.origin_z),
            span: Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32) * surface.spacing,
            contact_image: default(),
            contact_uv: Vec4::ZERO,
        }
    }

    pub(super) fn mesh(&mut self, mesh: &Mesh, local_to_world: &GlobalTransform) {
        let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { return };
        let verts: Vec<_> = pos
            .iter()
            .map(|p| {
                let w = local_to_world.transform_point(Vec3::from_array(*p));
                (w.xz(), w.y)
            })
            .collect();
        let indexed = mesh.indices();
        let mut idx =
            indexed.into_iter().flat_map(Indices::iter).chain(0..if indexed.is_none() { verts.len() } else { 0 });
        while let (Some(a), Some(b), Some(c)) = (idx.next(), idx.next(), idx.next()) {
            self.triangle([verts[a], verts[b], verts[c]]);
        }
    }

    fn triangle(&mut self, [(a, ay), (b, by), (c, cy)]: [(Vec2, f32); 3]) {
        let (ab, ac) = (b - a, c - a);
        let area = ab.perp_dot(ac);
        if !area.is_finite() || area.abs() < 1.0e-7 {
            return;
        }
        let (fab, fac, fby, fcy) = if area > 0. { (ab, ac, by, cy) } else { (ac, ab, cy, by) };
        let face = WaterFace {
            a,
            ab: fab,
            ac: fac,
            min_areas: Vec3::new((b - c).length(), fac.length(), fab.length()) * -EDGE_EPSILON,
            heights: Vec3::new(ay, fby, fcy),
        };
        let [a, b, c] = [a, b, c].map(|p| (p - self.min) / self.span * SIZE as f32);
        let (min, max, pad) = (a.min(b).min(c), a.max(b).max(c), Vec2::splat(EDGE_EPSILON) / self.span * SIZE as f32);
        let (first, last) = (tile(min - pad), tile(max + pad));
        for row in first.y..=last.y {
            for col in first.x..=last.x {
                self.tiles[(row * TILES + col) as usize].push(face);
            }
        }
        let (ab, ac) = (b - a, c - a);
        let area = ab.perp_dot(ac);
        if area.abs() < 1.0e-7 {
            return;
        }
        let lo = (min - Vec2::splat(0.5)).ceil().max(Vec2::ZERO).as_uvec2();
        let hi = (max - Vec2::splat(0.5)).floor().min(Vec2::splat(SIZE as f32 - 1.)).as_uvec2();
        for row in lo.y..=hi.y {
            for col in lo.x..=hi.x {
                let ap = Vec2::new(col as f32 + 0.5, row as f32 + 0.5) - a;
                let (v, w) = (ap.perp_dot(ac) / area, ab.perp_dot(ap) / area);
                let u = 1. - v - w;
                if u >= -0.00001 && v >= -0.00001 && w >= -0.00001 {
                    let px = &mut self.elevations[(row * SIZE + col) as usize];
                    *px = px.max(u * ay + v * by + w * cy);
                }
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in crate::production_voxel_renderer) fn map_elevations(&self) -> &[f32] {
        &self.elevations
    }
    pub(in crate::production_voxel_renderer) fn pixel(&self, col: u32, row: u32) -> f32 {
        self.elevations[(row * SIZE + col) as usize]
    }

    pub(super) fn bake_contacts(&mut self, images: &mut Assets<Image>) {
        let (mut first, mut last) = (UVec2::splat(SIZE), UVec2::ZERO);
        for (i, level) in self.elevations.iter().enumerate() {
            if level.is_finite() {
                let p = UVec2::new(i as u32 % SIZE, i as u32 / SIZE);
                (first, last) = (first.min(p), last.max(p));
            }
        }
        first = first.saturating_sub(UVec2::ONE);
        let end = (last + UVec2::ONE).min(UVec2::splat(SIZE - 1));
        if first.cmpge(end).any() {
            return;
        }
        let size = end - first;
        let mut data = Vec::with_capacity((size.x * size.y * 4) as usize);
        for z in first.y..end.y {
            for x in first.x..end.x {
                let h =
                    Vec4::new(self.pixel(x, z), self.pixel(x + 1, z), self.pixel(x, z + 1), self.pixel(x + 1, z + 1));
                let lo = h.min_element();
                if lo > 0. && lo < 256. && h.max_element() <= lo + 0.5 {
                    let [hi, frac] = ((lo * 256.) as u16).to_be_bytes();
                    data.extend_from_slice(&[hi, frac, 255, 0]);
                } else {
                    data.extend_from_slice(&[0; 4]);
                }
            }
        }
        let mut image = Image::new(
            Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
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
        self.elevations.iter().filter(|h| h.is_finite()).count()
    }

    pub(in crate::production_voxel_renderer) fn height(&self, at: Vec2) -> f32 {
        if let Some(s) = &self.edited {
            if s.flood().depth.contains_key(&alife_world::shaping::at(at.x, at.y)) {
                return s.water_height_at(at.x, at.y).unwrap_or(f32::NEG_INFINITY);
            }
        }
        let uv = (at - self.min) / self.span;
        if uv.cmpge(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all() {
            let t = tile(uv * SIZE as f32);
            self.tiles[(t.y * TILES + t.x) as usize]
                .iter()
                .filter_map(|f| f.height(at))
                .fold(f32::NEG_INFINITY, f32::max)
        } else {
            f32::NEG_INFINITY
        }
    }
}

pub(super) fn feathered_waterfall_edges(mesh: &Mesh) -> Option<Image> {
    const ROWS: usize = 256;
    const INSET_ROWS: usize = 5;
    let VertexAttributeValues::Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)? else { return None };
    let indices: Vec<_> = mesh.indices().map_or_else(|| (0..uv.len()).collect(), |i| i.iter().collect());
    let mut outline = [(1.0_f32, 0.0_f32); ROWS];
    for face in indices.as_chunks::<3>().0 {
        let [a, b, c] = face.map(|i| uv[i]);
        for ([ax, ay], [bx, by]) in [(a, b), (b, c), (c, a)] {
            let dy = by - ay;
            if dy.abs() < 1e-6 {
                continue;
            }
            let first = ((ay.min(by) * ROWS as f32 - 0.5).ceil() as usize).min(ROWS);
            let end = ((ay.max(by) * ROWS as f32 + 0.5).ceil() as usize).min(ROWS);
            for (row, (lo, hi)) in outline.iter_mut().enumerate().take(end).skip(first) {
                let t = ((row as f32 + 0.5) / ROWS as f32 - ay) / dy;
                if (0.0..=1.0).contains(&t) {
                    let x = ax + (bx - ax) * t;
                    (*lo, *hi) = (lo.min(x), hi.max(x));
                }
            }
        }
    }
    let mut inset = outline;
    for (row, b) in inset.iter_mut().enumerate() {
        for &(lo, hi) in &outline[row.saturating_sub(INSET_ROWS)..(row + INSET_ROWS + 1).min(ROWS)] {
            (b.0, b.1) = (b.0.max(lo), b.1.min(hi));
        }
    }
    let bytes = inset
        .iter()
        .enumerate()
        .flat_map(|(r, &(lo, hi))| {
            let (l, rr) = (inset[r.saturating_sub(2)], inset[(r + 2).min(ROWS - 1)]);
            let pack = |x: f32| ((x.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes();
            let [a, b] = pack(((lo * 2.0 + l.0 + rr.0) * 0.25).max(outline[r].0));
            let [c, d] = pack(((hi * 2.0 + l.1 + rr.1) * 0.25).min(outline[r].1));
            [a, b, c, d]
        })
        .collect();
    let mut image = Image::new(
        Extent3d { width: 1, height: ROWS as u32, depth_or_array_layers: 1 },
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
    fn projected_water_tracks_triangles_tile_edges_and_estuary_heights() {
        let terrain = alife_world::island_v2_terrain();
        let surface = terrain.surface();
        let edge = 10. * (surface.width - 1) as f32 * surface.spacing / SIZE as f32;
        let offset = GlobalTransform::from_translation(Vec3::new(surface.origin_x, 0., surface.origin_z));
        let mut mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0., 4., 0.], [edge, 8., 0.], [0., 4., edge]]);
        for indexed in [false, true] {
            if indexed {
                mesh.insert_indices(Indices::U32(vec![0, 1, 2]));
            }
            let mut r = BakedWater::new(surface);
            r.mesh(&mesh, &offset);
            assert!((r.pixel(2, 2) - 5.).abs() < 0.0001 && r.pixel(8, 8) == f32::NEG_INFINITY);
            let at = |x, z| r.height(r.min + Vec2::new(x, z) * (edge / 10.));
            assert!((at(2.99, 2.) - 5.196).abs() < 0.0001 && (at(3.01, 2.) - 5.204).abs() < 0.0001);
            assert!(at(4.1, 5.2).is_finite() && at(4.8, 5.4) == f32::NEG_INFINITY);
        }

        let mut water = BakedWater::new(surface);
        let tile_e = (SIZE / TILES) as f32;
        let (min, span) = (water.min, water.span);
        let wp = |x, z| min + Vec2::new(x, z) * span / SIZE as f32;
        let (a, b, c) = (wp(tile_e - 0.25, 2.), wp(tile_e + 0.25, 2.), wp(tile_e, 4.));
        water.triangle([(a, 6.), (b, 4.), (c, 5.)]);
        water.triangle([(a, 4.), (b, 6.), (c, 5.)]);
        assert_eq!(water.covered_cells(), 0);
        for dx in [-0.1, 0.1] {
            assert!((water.height(wp(tile_e + dx, 2.5)) - 5.4).abs() < 0.0001);
        }

        let (va, vb, vc) = (
            Vec3::new(39.375, 17.843304, 2.8125),
            Vec3::new(41.209072, 17.74112, 4.646571),
            Vec3::new(40.095287, 17.843304, 2.8125),
        );
        let (mid, dry) = ((vb + vc) * 0.5, ((vb + vc) * 0.5).xz() + (((vb + vc) * 0.5) - va).xz().normalize() * 0.002);
        for verts in [[va, vb, vc], [vc, vb, va]] {
            let mut w = BakedWater::new(surface);
            w.triangle(verts.map(|v| (v.xz(), v.y)));
            assert!((w.height(mid.xz()) - mid.y).abs() < 0.00001 && w.height(dry) == f32::NEG_INFINITY);
        }

        let mut est = BakedWater::new(surface);
        let (ea, eb, ec) = (Vec2::new(78.75, 315.), Vec2::new(81.5625, 317.63684), Vec2::new(81.5625, 315.));
        est.triangle([(ea, 0.115), (eb, -0.4399493), (ec, 0.115)]);
        est.triangle([(ea, 12.), (eb, 12.), (eb, 12.)]);
        assert!(
            (est.height(ea) - 0.115).abs() < 0.00001 && (est.height((ea + eb + ec) / 3.) + 0.0699831).abs() < 0.00001
        );
        let (cb, cc) = (Vec2::new(312.15598, 129.375), Vec2::new(312.15857, 129.34605));
        est.triangle([(Vec2::new(309.375, 126.5625), 0.10625), (cb, -0.8407505), (cc, -0.8411805)]);
        assert!((est.height((cb + cc) * 0.5) + 0.8409655).abs() < 0.00001);
        for p in [Vec2::ZERO, est.min - Vec2::ONE, est.min + est.span] {
            assert_eq!(est.height(p), f32::NEG_INFINITY);
        }
    }

    #[test]
    fn water_contacts_align_filter_and_reject_steep_or_dry_corners() {
        let mk = || {
            let mut w = BakedWater::new(alife_world::island_v2_terrain().surface());
            w.min = Vec2::new(-79., 15.);
            w.span = Vec2::new(1.5, 2.25) * SIZE as f32;
            w
        };
        let bake = |w: &mut BakedWater| {
            let mut imgs = Assets::<Image>::default();
            w.bake_contacts(&mut imgs);
            imgs.remove(w.contact_image.id()).unwrap()
        };
        let texel = |img: &Image, x: u32, z: u32| {
            let b = img.data.as_ref().unwrap();
            let i = ((z * img.width() + x) * 4) as usize;
            Vec3::new(b[i] as f32, b[i + 1] as f32, b[i + 2] as f32) / 255.
        };
        let level = |rgb: Vec3| (rgb.x * 255. + rgb.y * (255. / 256.)) / rgb.z.max(0.0001);

        let mut w = mk();
        let (x, z) = (SIZE / TILES - 1, 29);
        for (row, hs) in [[19.999, 20., 20.25], [20.25; 3]].into_iter().enumerate() {
            let s = ((z + row as u32) * SIZE + x) as usize;
            w.elevations[s..s + 3].copy_from_slice(&hs);
        }
        let img = bake(&mut w);
        assert_eq!(
            (img.texture_descriptor.format, img.sampler.clone(), img.width(), img.height()),
            (TextureFormat::Rgba8Unorm, ImageSampler::linear(), 4, 3)
        );
        for col in 1..=2 {
            let world = w.min + Vec2::new((x + col) as f32, (z + 1) as f32) * w.span / SIZE as f32;
            assert!(
                (((world - w.contact_uv.xy()) * w.contact_uv.zw()) * Vec2::new(4., 3.) - 0.5)
                    .distance(Vec2::new(col as f32, 1.))
                    < 0.0001
            );
        }
        let (a, b) = (texel(&img, 1, 1), texel(&img, 2, 1));
        assert_eq!((a * 255., b * 255.), (Vec3::new(19., 255., 255.), Vec3::new(20., 0., 255.)));
        assert!((level(a.lerp(b, 0.5)) - (20. - 1. / 512.)).abs() < 0.00001);

        let mut w = mk();
        for rz in 31..=32 {
            w.elevations[(rz * SIZE + 73) as usize..(rz * SIZE + 75) as usize].fill(29.75);
        }
        let img = bake(&mut w);
        let wet = texel(&img, 1, 1);
        for (cx, cz) in [(0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (2, 2)] {
            assert_eq!(texel(&img, cx, cz), Vec3::ZERO);
            assert!((level(Vec3::ZERO.lerp(wet, 0.75)) - 29.75).abs() < 0.00001);
        }

        let mut w = mk();
        let base = ((SIZE - 2) * SIZE) as usize;
        for (corners, exp) in [
            ([12., 12.5, 12.25, 12.125], 12.),
            ([12., 12., 12., 12.501], 0.),
            ([12., 12., f32::NEG_INFINITY, 12.], 0.),
            ([0.; 4], 0.),
            ([-0.25; 4], 0.),
            ([256.; 4], 0.),
        ] {
            w.elevations[base..base + 2].copy_from_slice(&corners[..2]);
            w.elevations[base + SIZE as usize..base + SIZE as usize + 2].copy_from_slice(&corners[2..]);
            let img = bake(&mut w);
            let s = texel(&img, 0, 1);
            assert!(
                (img.width(), img.height()) == (2, 2)
                    && s.z == if exp > 0. { 1. } else { 0. }
                    && (level(s) - exp).abs() < 0.00001
            );
        }
    }
}
