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

