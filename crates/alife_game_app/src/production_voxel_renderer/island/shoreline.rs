//! Shingle bars and rushes follow the baked lake, stream and ocean edges.
//! Decorative only. Root positions come from the bare bed, never the bridge deck.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

type BankMaterial = ExtendedMaterial<StandardMaterial, ShingleDetail>;

#[derive(Asset, AsBindGroup, TypePath, Clone)]
struct ShingleDetail {
    #[uniform(100)]
    quartz: Vec4,
}

impl MaterialExtension for ShingleDetail {
    fn fragment_shader() -> ShaderRef {
        "shaders/island_shingle.wgsl".into()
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
    // The visibility shader fades from the entity's translation even if
    // CPU culling uses the mesh bounds. Put both at the local bank.
    fn recenter(&mut self) -> Vec3 {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &v in &self.vertices {
            lo = lo.min(Vec3::from_array(v));
            hi = hi.max(Vec3::from_array(v));
        }
        let center = (lo + hi) * 0.5;
        for v in &mut self.vertices {
            *v = (Vec3::from_array(*v) - center).to_array();
        }
        center
    }

    fn pebble(&mut self, base: Vec3, up: Vec3, seed: u32, level: f32) {
        use foliage::scatter;
        let radius = 0.052 + 0.37 * scatter(seed).powi(3);
        let sides = if radius < 0.12 { 7 } else { 9 };
        let ratio = 0.48 + scatter(seed + 1) * 0.48;
        let angle = scatter(seed + 2) * std::f32::consts::TAU;
        let major = Vec3::new(angle.cos(), 0., angle.sin());
        let minor = major.cross(up).normalize();
        let major = up.cross(minor);
        // Mostly slate and sandstone, with occasional ironstone and pale quartz.
        let mineral = scatter(seed + 3);
        let color = if mineral < 0.32 {
            Vec3::new(0.105, 0.138, 0.166)
        } else if mineral < 0.77 {
            Vec3::new(0.335, 0.258, 0.173)
        } else if mineral < 0.9 {
            Vec3::new(0.295, 0.143, 0.078)
        } else {
            Vec3::new(0.51, 0.465, 0.37)
        } * (0.68 + 0.6 * scatter(seed + 15));
        let lean = (scatter(seed + 4) - 0.5) * 0.51;
        let thickness = 0.68 + 0.56 * scatter(seed + 14);
        for (j, (height, width)) in [
            (-0.48, 0.81),
            (0.08, 1.),
            (0.32, 0.83),
            (0.44, 0.52),
            (0.48, 0.),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = self.vertices.len() as u32;
            for i in 0..sides {
                let theta = i as f32 * std::f32::consts::TAU / sides as f32;
                let (sin, cos) = theta.sin_cos();
                let side = major * cos + minor * (ratio * sin);
                let r = width * (0.79 + scatter(seed + 5 + i) * 0.29);
                let top = height * thickness + r * (0.12 * scatter(seed + 25 + i) - 0.06);
                let v = base + radius * (side * r + major * lean * height + up * top * ratio);
                // The short axis curves more sharply around an oval stone.
                let outward = major * (cos * ratio) + minor * sin;
                let normal = (outward * width * width + up * (height + 0.26)).normalize();
                self.vertices.push(v.to_array());
                self.normals.push(normal.to_array());
                // Pack height above the local water plane before recentering.
                // Keep alpha 1.0 reserved for rushes in island_shingle.wgsl.
                let shore_height = (0.4 + (v.y - level) * 0.5).clamp(0.0, 0.8);
                let shade = 0.32 + height.max(0.0) * 1.41;
                self.colors
                    .push((color * shade).extend(shore_height).to_array());
                if j > 0 {
                    let a = offset + i;
                    let b = offset + (i + 1) % sides;
                    self.triangles.extend([a - sides, a, b - sides]);
                    if width > 0.0 {
                        self.triangles.extend([b - sides, a, b]);
                    }
                }
            }
        }
    }
    // A fan of curved, tapered blades. Both sides share the same soft
    // upward normals so backlit leaves stay readable in the bank shadow.
    fn rush(&mut self, base: Vec3, seed: u32) {
        use foliage::scatter;
        let size = 0.46 + scatter(seed) * 0.57;
        let olive =
            Vec3::new(0.075, 0.159, 0.026).lerp(Vec3::new(0.32, 0.33, 0.042), scatter(seed + 1));
        for j in 0..12 {
            let key = seed + 13 * j;
            let dir = Vec2::from_angle(scatter(key + 2) * std::f32::consts::TAU);
            let axis = Vec3::new(dir.x, 0., dir.y);
            let edge = axis.cross(Vec3::Y);
            let bend = 0.09 + 0.65 * scatter(key + 3);
            let height = size * (1.18 - bend * 0.78) * (0.69 + scatter(key + 4) * 0.44);
            let width = 0.013 + 0.019 * scatter(key + 5);
            let root = base + axis * (0.028 + 0.055 * scatter(key + 6)) - Vec3::Y * 0.079;
            let tint = olive * (0.62 + 0.72 * scatter(key + 7));
            let index = self.vertices.len() as u32;
            for (t, w) in [(0.0, 0.66), (0.48, 1.0), (0.83, 0.55), (1.0, 0.0)] {
                let center =
                    root + height * (axis * bend * t * t + Vec3::Y * t * (1.0 - 0.48 * bend * t));
                let normal = (axis + Vec3::Y * (0.34 + t * 0.56)).normalize();
                for side in [-1.0, 1.0] {
                    self.vertices
                        .push((center + edge * (side * w * width)).to_array());
                    self.normals.push(normal.to_array());
                    self.colors.push(
                        (tint * (0.18 + t * 1.04 + 0.085 * side))
                            .extend(1.0)
                            .to_array(),
                    );
                    if w == 0.0 {
                        break;
                    }
                }
            }
            for i in 0..5 {
                let a = index + i;
                self.triangles.extend([a, a + 1, a + 2, a, a + 2, a + 1]);
            }
        }
    }
}

fn shore_bars(
    surface: &alife_world::TerrainSurface,
    water: &water_surface::BakedWater,
) -> BTreeMap<(usize, usize), Shingle> {
    use foliage::scatter;
    let mut clusters = BTreeMap::<(usize, usize), Shingle>::new();
    for z in 0..surface.depth {
        for x in 0..surface.width {
            let seed = ((z * surface.width + x) as u32).wrapping_mul(811);
            let center = Vec2::new(
                surface.origin_x + x as f32 * surface.spacing,
                surface.origin_z + z as f32 * surface.spacing,
            );
            let level = water.height(center).max(0.0);
            let Some(bed) = surface.bed_height(center.x, center.y) else {
                continue;
            };
            if bed >= level || level - bed > 4.0 {
                continue;
            }
            // Trace from submerged grid vertices up to the contour, so a
            // narrow, steep shore can be found between two dry land samples.
            for (j, step) in [Vec2::X, Vec2::Y, Vec2::NEG_X, Vec2::NEG_Y]
                .into_iter()
                .enumerate()
            {
                let key = seed + j as u32 * 191;
                if scatter(key) > 0.68 {
                    continue;
                }
                let end = center + step * surface.spacing;
                let Some(top) = surface.bed_height(end.x, end.y) else {
                    continue;
                };
                if top <= level {
                    continue;
                }
                let bank = center.lerp(end, (level - bed) / (top - bed));
                let lush = level > 0.5 && scatter(key + 1) < 0.44;
                // Keep a loose scatter above the wash and a tighter pocket
                // along the actual contour, even on a diagonal bank.
                let uphill = surface
                    .sample(bank.x, bank.y)
                    .and_then(|(_, slope)| Vec2::from_array(slope).try_normalize())
                    .unwrap_or(step);
                for i in 0..9 {
                    let k = key + 2 + 19 * i;
                    let along = scatter(k) - 0.5;
                    let across = scatter(k + 1) - 0.32;
                    let at = if i < 5 {
                        bank + step.perp() * along * 2.9 + step * across * 1.42
                    } else {
                        bank + uphill.perp() * along * 1.8 + uphill * across * 0.65
                    };
                    let Some((y, slope)) = surface.sample(at.x, at.y) else {
                        continue;
                    };
                    // A bar can span several metres of sloping river. Use the
                    // water beneath this stone for both placement and its wet
                    // line. Beyond the mesh edge retain the bank's level.
                    let local = if level > 0.0 { water.height(at) } else { 0.0 };
                    let waterline = if local.is_finite() {
                        local.max(0.0)
                    } else {
                        level
                    };
                    let rise = y - waterline;
                    if !(-0.16..0.58).contains(&rise)
                        || Vec2::from_array(slope).length_squared() > 1.75
                        || surface.bed_height(at.x, at.y) != Some(y)
                    {
                        continue;
                    }
                    let up = Vec3::new(-slope[0], 1.0, -slope[1]).normalize();
                    let batch = clusters.entry((x / 16, z / 16)).or_default();
                    let base = Vec3::new(at.x, y, at.y);
                    batch.pebble(base, up, k + 2, waterline);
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
    let (Some(island), Some(water)) = (
        world.get_resource::<IslandAssets>(),
        world.get_resource::<water_surface::BakedWater>(),
    ) else {
        return;
    };
    let clusters = shore_bars(&island.surface, water);
    let material = world
        .resource_mut::<Assets<BankMaterial>>()
        .add(BankMaterial {
            base: StandardMaterial {
                perceptual_roughness: 0.72,
                ..default()
            },
            extension: ShingleDetail {
                quartz: Vec4::new(0.48, 0.43, 0.31, 0.45),
            },
        });
    for mut batch in clusters.into_values() {
        let center = batch.recenter();
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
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
            VisibilityRange {
                start_margin: 0.0..0.0,
                end_margin: 57.0..75.0,
                use_aabb: false,
            },
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fade_origin_tracks_distant_bank_without_moving_the_geometry() {
        let at = Vec3::new(15., 10., 137.);
        let mut batch = Shingle::default();
        batch.pebble(at, Vec3::Y, 231, at.y);
        batch.rush(at, 238);
        let before = batch.vertices.clone();
        let origin = batch.recenter();
        assert!(origin.distance(at) < 1.);
        for (local, world) in batch.vertices.iter().zip(before) {
            assert!(
                (origin + Vec3::from_array(*local)).distance(Vec3::from_array(world)) < 0.00002
            );
        }
    }

    #[test]
    fn tilted_stones_keep_a_level_waterline_after_recentering() {
        let bank = Vec3::new(15., 9.65, 137.);
        let mut batch = Shingle::default();
        let up = Vec3::new(0.2, 1., -0.3).normalize();
        batch.pebble(bank, up, 261, bank.y);
        let stone_end = batch.vertices.len();
        batch.rush(bank, 82);
        let center = batch.recenter();
        for (v, color) in batch.vertices.iter().zip(&batch.colors).take(stone_end) {
            let rise = (color[3] - 0.4) * 2.0;
            assert!((v[1] + center.y - rise - bank.y).abs() < 0.00001);
            assert!(color[3] < 0.9);
        }
        assert!(batch.colors[stone_end..].iter().all(|c| c[3] == 1.0));
    }

    #[test]
    fn bank_batches_have_valid_indices_and_no_degenerate_faces() {
        let mut batch = Shingle::default();
        for seed in [258, 261] {
            batch.pebble(Vec3::ZERO, Vec3::new(0.2, 1., -0.3).normalize(), seed, 0.);
        }
        batch.rush(Vec3::ZERO, 82);
        assert_eq!(batch.normals.len(), batch.vertices.len());
        assert_eq!(batch.colors.len(), batch.vertices.len());
        for tri in batch.triangles.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from_array(batch.vertices[tri[i] as usize]));
            assert!((b - a).cross(c - a).length_squared() > 0.);
        }
    }
}
