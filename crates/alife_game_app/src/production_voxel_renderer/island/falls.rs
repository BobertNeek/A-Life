//! The three breaks in the Mist Falls river. The water mesh still defines
//! the banks, depth and pool elevations. These free jets leave its surface.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    pbr::Material,
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};
use foliage::scatter;

#[derive(Clone, Copy)]
pub(super) struct Chute {
    pub lip: Vec3,
    pub impact: Vec3,
    pub width: f32,
}

// Cross sections of the authored Mist_Falls mesh, from north to south.
// Each fall clears the shallow incline behind it and enters the next pool.
pub(super) const CHUTES: [Chute; 3] = [
    Chute {
        lip: Vec3::new(-11.0, 66.754, -191.55),
        impact: Vec3::new(-7.1, 47.35, -181.55),
        width: 5.75,
    },
    Chute {
        lip: Vec3::new(-5.0, 46.049, -151.90),
        impact: Vec3::new(-9.2, 29.75, -143.85),
        width: 6.45,
    },
    Chute {
        lip: Vec3::new(-12.0, 28.329, -116.45),
        impact: Vec3::new(-17.7, 19.16, -107.80),
        width: 8.65,
    },
];

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct Torrent {
    #[uniform(0)]
    pub light: materials::SkyLight,
    #[texture(1)]
    #[sampler(2)]
    pub waves: Handle<Image>,
    #[uniform(3)]
    pub quality: u32,
}

impl Material for Torrent {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_falls.wgsl".into()
    }
    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    // The river and all three cataracts belong to a single transparent
    // glTF mesh with a remote centre. Composite spray after that surface.
    fn depth_bias(&self) -> f32 {
        380.0
    }
    fn enable_shadows() -> bool {
        false
    }
    fn enable_prepass() -> bool {
        false
    }
}

#[derive(Default)]
struct Jets {
    points: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    params: Vec<[f32; 4]>,
    indices: Vec<u16>,
}

impl Jets {
    fn quad(&mut self, a: u16, b: u16, c: u16, d: u16) {
        // The sheet can also be seen looking downstream from the rim.
        self.indices.extend([a, c, b, b, c, d, b, c, a, d, c, b]);
    }

    fn stream(&mut self, fall: Chute, seed: u32, lane: f32, radius: f32, layer: u32) {
        let s = scatter(seed);
        let broad = layer == 0;
        let offset = if broad { 0.0 } else { 0.36 + 1.65 * s };
        let width = if broad { 16 } else { 4 };
        let drop = fall.lip.y - fall.impact.y + 0.48;
        let seconds = (2.0 * drop / 9.81).sqrt();
        for j in 0..=32 {
            let t = j as f32 / 32.0;
            let mut mid = fall.lip.lerp(fall.impact, t);
            mid.y = fall.lip.y - drop * t * t;
            mid.z += offset * t + 0.22 * t * (1.0 - t);
            mid.x += lane * fall.width * (1.0 + 0.31 * t)
                + (scatter(seed + 1) - 0.5) * t * if broad { 0.0 } else { 1.18 };
            for k in 0..=width {
                let side = 2.0 * k as f32 / width as f32 - 1.0;
                let across = side * radius * (1.0 + t * (0.25 + 0.12 * (s * 15.0 + t * 8.0).sin()));
                let phase = across * 4.1 + s * 13.0;
                let fluting =
                    0.18 * (phase + 1.6 * t).sin() + 0.081 * (phase * 2.31 - 4.1 * t).cos();
                let mut p = mid + Vec3::X * across;
                p.z += fluting * (0.21 + 0.79 * t) + (k as f32 * 1.3 + s * 20.).sin() * 0.065;
                p.y += fluting * (1.0 - t) * 0.34 * (t / 0.06).min(1.0);
                self.points.push(p.to_array());
                self.uv.push([side, t]);
                self.params.push([s, radius, seconds, layer as f32]);
                if j > 0 && k > 0 {
                    let d = self.points.len() as u16 - 1;
                    let b = d - (width + 1);
                    self.quad(b - 1, b, d - 1, d);
                }
            }
        }
    }

    fn particles(&mut self, fall: Chute, seed: u32) {
        for i in 0..310 {
            let key = seed + 151 + 7 * i;
            let s = scatter(key);
            let lane = (scatter(key + 1) - 0.5) * fall.width * 1.13;
            let kind = if i < 38 { 2.0 } else { 3.0 };
            let base = fall.impact + Vec3::new(lane, 0.18, 0.37 + 1.1 * scatter(key + 2));
            let a = self.points.len() as u16;
            for uv in [[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]] {
                self.points.push(base.to_array());
                self.uv.push(uv);
                self.params
                    .push([s, scatter(key + 3), scatter(key + 4), kind]);
            }
            self.quad(a, a + 1, a + 2, a + 3);
        }
    }

    fn build(fall: Chute, seed: u32) -> Self {
        let mut mesh = Self::default();
        mesh.stream(fall, seed, 0., fall.width * 0.49, 0);
        for i in 0..13 {
            let lane = ((i as f32 + 0.28 + 0.44 * scatter(seed + i * 9 + 2)) / 13.0 - 0.5) * 1.09;
            let radius = fall.width * (0.021 + 0.056 * scatter(seed + i * 9 + 3));
            mesh.stream(fall, seed + 9 * i + 5, lane, radius, 1);
        }
        mesh.particles(fall, seed);
        mesh
    }
}

pub(super) fn spawn(world: &mut World, material: Handle<Torrent>) {
    for (index, fall) in CHUTES.into_iter().enumerate() {
        let mut jets = Jets::build(fall, 4701 + index as u32 * 5000);
        // Use a local origin for bounds and transparent sorting.
        let center = fall.impact.lerp(fall.lip, 0.5);
        for p in &mut jets.points {
            *p = (Vec3::from_array(*p) - center).to_array();
        }
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, jets.points)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, jets.uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, jets.params)
        .with_inserted_indices(Indices::U16(jets.indices));
        let handle = world.resource_mut::<Assets<Mesh>>().add(mesh);
        world.spawn((
            Name::new(format!("Mist Falls chute {}", index + 1)),
            Mesh3d(handle),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(center),
            // Shader-animated mist billows past the initial particle positions.
            bevy::camera::primitives::Aabb::from_min_max(Vec3::splat(-16.0), Vec3::splat(16.0)),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

#[test]
fn streams_follow_gravity_and_finish_below_each_pool() {
    for (index, fall) in CHUTES.into_iter().enumerate() {
        let jets = Jets::build(fall, 4701 + index as u32 * 5000);
        assert!(jets.points.len() < 5000);
        assert!(jets
            .indices
            .iter()
            .all(|&i| usize::from(i) < jets.points.len()));
        let center = |row: usize| Vec3::from_array(jets.points[row * 17 + 8]);
        assert!((center(0) - fall.lip).length() < 0.24);
        assert!(jets.points[..17].iter().all(|p| p[1] == fall.lip.y));
        assert!(center(32).y < fall.impact.y);
        assert!((center(32).xz() - fall.impact.xz()).length() < 0.37);
        assert!((center(16).y - fall.lip.lerp(fall.impact, 0.25).y).abs() < 0.24);
    }
}
