//! Shingle bars and rushes follow the baked lake, stream and ocean edges.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};
use foliage::scatter;
use std::f32::consts::TAU;

type BankMaterial = ExtendedMaterial<StandardMaterial, ShingleDetail>;

#[derive(Asset, AsBindGroup, TypePath, Clone)]
struct ShingleDetail {
    #[uniform(100)]
    quartz: Vec4,
}

impl MaterialExtension for ShingleDetail {
    fn fragment_shader() -> ShaderRef {
        "shaders/island_shingle.wesl".into()
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<BankMaterial>::default());
}

#[derive(Default)]
struct Shingle {
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    triangles: Vec<u32>,
}

impl Shingle {
    fn recenter(&mut self) -> Vec3 {
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for &v in &self.vertices {
            let p = Vec3::from_array(v);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let center = (lo + hi) * 0.5;
        for v in &mut self.vertices {
            *v = (Vec3::from_array(*v) - center).to_array();
        }
        center
    }

    fn pebble(&mut self, base: Vec3, up: Vec3, seed: u32, level: f32) {
        let radius = 0.052 + 0.37 * scatter(seed).powi(3);
        let sides = if radius < 0.12 { 7 } else { 9 };
        let (ratio, angle) = (0.48 + scatter(seed + 1) * 0.48, scatter(seed + 2) * TAU);
        let minor = Vec3::new(angle.cos(), 0., angle.sin()).cross(up).normalize();
        let major = up.cross(minor);
        let m = scatter(seed + 3);
        let color = (if m < 0.32 {
            Vec3::new(0.105, 0.138, 0.166)
        } else if m < 0.77 {
            Vec3::new(0.335, 0.258, 0.173)
        } else if m < 0.9 {
            Vec3::new(0.295, 0.143, 0.078)
        } else {
            Vec3::new(0.51, 0.465, 0.37)
        }) * (0.68 + 0.6 * scatter(seed + 15));
        let (lean, thickness) = ((scatter(seed + 4) - 0.5) * 0.51, 0.68 + 0.56 * scatter(seed + 14));
        for (j, (height, width)) in
            [(-0.48, 0.81), (0.08, 1.), (0.32, 0.83), (0.44, 0.52), (0.48, 0.)].into_iter().enumerate()
        {
            let offset = self.vertices.len() as u32;
            for i in 0..sides {
                let (sin, cos) = (i as f32 * TAU / sides as f32).sin_cos();
                let side = major * cos + minor * (ratio * sin);
                let r = width * (0.79 + scatter(seed + 5 + i) * 0.29);
                let top = height * thickness + r * (0.12 * scatter(seed + 25 + i) - 0.06);
                let v = base + radius * (side * r + major * lean * height + up * top * ratio);
                let n = ((major * (cos * ratio) + minor * sin) * width * width + up * (height + 0.26)).normalize();
                self.vertices.push(v.to_array());
                self.normals.push(n.to_array());
                self.colors.push(
                    (color * (0.32 + height.max(0.0) * 1.41))
                        .extend((0.4 + (v.y - level) * 0.5).clamp(0.0, 0.8))
                        .to_array(),
                );
                if j > 0 {
                    let (a, b) = (offset + i, offset + (i + 1) % sides);
                    self.triangles.extend([a - sides, a, b - sides]);
                    if width > 0.0 {
                        self.triangles.extend([b - sides, a, b]);
                    }
                }
            }
        }
    }

    fn rush(&mut self, base: Vec3, seed: u32) {
        let size = 0.46 + scatter(seed) * 0.57;
        let olive = Vec3::new(0.075, 0.159, 0.026).lerp(Vec3::new(0.32, 0.33, 0.042), scatter(seed + 1));
        for j in 0..12 {
            let key = seed + 13 * j;
            let dir = Vec2::from_angle(scatter(key + 2) * TAU);
            let axis = Vec3::new(dir.x, 0., dir.y);
            let edge = axis.cross(Vec3::Y);
            let bend = 0.09 + 0.65 * scatter(key + 3);
            let height = size * (1.18 - bend * 0.78) * (0.69 + scatter(key + 4) * 0.44);
            let width = 0.013 + 0.019 * scatter(key + 5);
            let root = base + axis * (0.028 + 0.055 * scatter(key + 6)) - Vec3::Y * 0.079;
            let tint = olive * (0.62 + 0.72 * scatter(key + 7));
            let idx = self.vertices.len() as u32;
            for (t, w) in [(0.0, 0.66), (0.48, 1.0), (0.83, 0.55), (1.0, 0.0)] {
                let center = root + height * (axis * bend * t * t + Vec3::Y * t * (1.0 - 0.48 * bend * t));
                let normal = (axis + Vec3::Y * (0.34 + t * 0.56)).normalize();
                for side in [-1.0, 1.0] {
                    self.vertices.push((center + edge * (side * w * width)).to_array());
                    self.normals.push(normal.to_array());
                    self.colors.push((tint * (0.18 + t * 1.04 + 0.085 * side)).extend(1.0).to_array());
                    if w == 0.0 {
                        break;
                    }
                }
            }
            for i in 0..5 {
                let a = idx + i;
                self.triangles.extend([a, a + 1, a + 2, a, a + 2, a + 1]);
            }
        }
    }
}

fn shore_bars(
    surface: &alife_world::TerrainSurface,
    water: &water_surface::BakedWater,
) -> BTreeMap<(usize, usize), Shingle> {
    let mut clusters = BTreeMap::<(usize, usize), Shingle>::new();
    for z in 0..surface.depth {
        for x in 0..surface.width {
            let seed = ((z * surface.width + x) as u32).wrapping_mul(811);
            let center =
                Vec2::new(surface.origin_x + x as f32 * surface.spacing, surface.origin_z + z as f32 * surface.spacing);
            let level = water.height(center).max(0.0);
            let Some(bed) = surface.bed_height(center.x, center.y) else { continue };
            if bed >= level || level - bed > 4.0 {
                continue;
            }
            for (j, step) in [Vec2::X, Vec2::Y, Vec2::NEG_X, Vec2::NEG_Y].into_iter().enumerate() {
                let key = seed + j as u32 * 191;
                if scatter(key) > 0.68 {
                    continue;
                }
                let end = center + step * surface.spacing;
                let Some(top) = surface.bed_height(end.x, end.y).filter(|&t| t > level) else { continue };
                let bank = center.lerp(end, (level - bed) / (top - bed));
                let lush = level > 0.5 && scatter(key + 1) < 0.44;
                let uphill = surface
                    .sample(bank.x, bank.y)
                    .and_then(|(_, s)| Vec2::from_array(s).try_normalize())
                    .unwrap_or(step);
                for i in 0..9 {
                    let k = key + 2 + 19 * i;
                    let (along, across) = (scatter(k) - 0.5, scatter(k + 1) - 0.32);
                    let at = if i < 5 {
                        bank + step.perp() * along * 2.9 + step * across * 1.42
                    } else {
                        bank + uphill.perp() * along * 1.8 + uphill * across * 0.65
                    };
                    let Some((y, slope)) = surface.sample(at.x, at.y) else { continue };
                    let local = if level > 0.0 { water.height(at) } else { 0.0 };
                    let waterline = if local.is_finite() { local.max(0.0) } else { level };
                    let rise = y - waterline;
                    if !(-0.16..0.58).contains(&rise)
                        || Vec2::from_array(slope).length_squared() > 1.75
                        || surface.bed_height(at.x, at.y) != Some(y)
                    {
                        continue;
                    }
                    let batch = clusters.entry((x / 16, z / 16)).or_default();
                    let base = Vec3::new(at.x, y, at.y);
                    batch.pebble(base, Vec3::new(-slope[0], 1.0, -slope[1]).normalize(), k + 2, waterline);
                    if lush && i < 3 && (-0.085..0.34).contains(&rise) {
                        batch.rush(base, k + 4);
                    }
                }
            }
        }
    }
    clusters
}

pub(super) fn spawn(world: &mut World) {
    let (Some(island), Some(water)) =
        (world.get_resource::<IslandAssets>(), world.get_resource::<water_surface::BakedWater>())
    else {
        return;
    };
    let clusters = shore_bars(&island.surface, water);
    let material = world.resource_mut::<Assets<BankMaterial>>().add(BankMaterial {
        base: StandardMaterial { perceptual_roughness: 0.72, ..default() },
        extension: ShingleDetail { quartz: Vec4::new(0.48, 0.43, 0.31, 0.45) },
    });
    for mut batch in clusters.into_values() {
        let center = batch.recenter();
        let mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, batch.vertices)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, batch.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, batch.colors)
            .with_inserted_indices(Indices::U32(batch.triangles));
        let handle = world.resource_mut::<Assets<Mesh>>().add(mesh);
        world.spawn((
            Name::new("Shore shingle and rushes"),
            Transform::from_translation(center),
            Mesh3d(handle),
            MeshMaterial3d(material.clone()),
            VisibilityRange { start_margin: 0.0..0.0, end_margin: 57.0..75.0, use_aabb: false },
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}
