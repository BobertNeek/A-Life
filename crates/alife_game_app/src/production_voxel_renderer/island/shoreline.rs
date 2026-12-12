//! Small exposed shingle bars follow the baked lake, stream and ocean edges.
//! These stones sit inside the terrain contact tolerance and have no gameplay IDs.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    mesh::{Indices, PrimitiveTopology},
};

#[derive(Default)]
struct Shingle {
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    triangles: Vec<u32>,
}

impl Shingle {
    fn pebble(&mut self, base: Vec3, seed: u32, wet: f32) {
        use foliage::scatter;
        let radius = 0.048 + 0.23 * scatter(seed).powi(2);
        let ratio = 0.48 + scatter(seed + 1) * 0.48;
        let angle = scatter(seed + 2) * std::f32::consts::TAU;
        let major = Vec3::new(angle.cos(), 0., angle.sin());
        let minor = major.cross(Vec3::Y);
        let color = Vec3::new(0.095, 0.10, 0.11)
            .lerp(Vec3::new(0.48, 0.39, 0.26), scatter(seed + 3))
            * (1.0 - 0.44 * wet);
        for (j, (height, width)) in [(-0.48, 0.85), (0.11, 1.), (0.43, 0.60), (0.49, 0.)]
            .into_iter()
            .enumerate()
        {
            let offset = self.vertices.len() as u32;
            for i in 0..7 {
                let theta = i as f32 * std::f32::consts::TAU / 7.;
                let side = major * theta.cos() + minor * (ratio * theta.sin());
                let r = width * (0.81 + scatter(seed + 5 + i) * 0.24);
                let v = base + radius * (side * r + Vec3::Y * height * ratio);
                let normal = (side * width + Vec3::Y * (height + 0.44)).normalize();
                self.vertices.push(v.to_array());
                self.normals.push(normal.to_array());
                self.colors
                    .push((color * (0.65 + height * 0.71)).extend(1.).to_array());
                if j > 0 {
                    let a = offset + i;
                    let b = offset + (i + 1) % 7;
                    self.triangles.extend([a - 7, a, b - 7]);
                    if j < 3 {
                        self.triangles.extend([b - 7, a, b]);
                    }
                }
            }
        }
    }
}

pub(super) fn spawn(world: &mut World) {
    use foliage::scatter;
    let (Some(island), Some(water)) = (
        world.get_resource::<IslandAssets>(),
        world.get_resource::<water_surface::BakedWater>(),
    ) else {
        return;
    };
    let surface = &island.surface;
    let mut clusters = BTreeMap::<(usize, usize), Shingle>::new();
    for z in (0..surface.depth).step_by(2) {
        for x in (0..surface.width).step_by(2) {
            let seed = ((z * surface.width + x) as u32).wrapping_mul(641);
            if scatter(seed) > 0.39 {
                continue;
            }
            let center = Vec2::new(
                surface.origin_x + x as f32 * surface.spacing,
                surface.origin_z + z as f32 * surface.spacing,
            );
            let level = water.height(center).max(0.);
            let Some(y) = surface.height(center.x, center.y) else {
                continue;
            };
            if (y - level).abs() > 0.8 {
                continue;
            }
            for i in 0..11 {
                let n = seed + 16 + i * 19;
                let at = center + Vec2::new(scatter(n) - 0.5, scatter(n + 1) - 0.5) * 3.3;
                let Some((y, slope)) = surface.sample(at.x, at.y) else {
                    continue;
                };
                let bank = y - level;
                if !(-0.07..0.64).contains(&bank) || Vec2::from_array(slope).length_squared() > 0.32
                {
                    continue;
                }
                clusters.entry((x / 32, z / 32)).or_default().pebble(
                    Vec3::new(at.x, y, at.y),
                    n + 2,
                    (1. - bank * 2.).clamp(0., 1.),
                );
            }
        }
    }
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            perceptual_roughness: 0.52,
            ..default()
        });
    for batch in clusters.into_values() {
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
            Name::new("Shore shingle"),
            Mesh3d(handle),
            MeshMaterial3d(material.clone()),
            VisibilityRange {
                start_margin: 0.0..0.0,
                end_margin: 57.0..75.0,
                use_aabb: true,
            },
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}
