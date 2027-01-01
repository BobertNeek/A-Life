//! The three breaks in the Mist Falls river.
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
    approach_grade: f32,
}

pub(super) const CHUTES: [Chute; 3] = [
    Chute {
        lip: Vec3::new(-11.0, 66.754, -191.55),
        impact: Vec3::new(-7.1, 47.35, -181.55),
        width: 5.75,
        approach_grade: 0.043,
    },
    Chute {
        lip: Vec3::new(-5.0, 46.049, -151.90),
        impact: Vec3::new(-9.2, 29.75, -143.85),
        width: 6.45,
        approach_grade: 0.043,
    },
    Chute {
        lip: Vec3::new(-12.0, 28.329, -116.45),
        impact: Vec3::new(-17.7, 19.16, -107.80),
        width: 8.65,
        approach_grade: 0.159,
    },
];

impl Chute {
    fn drop_height(self) -> f32 {
        self.lip.y - self.impact.y + 0.48
    }
    fn flight_seconds(self) -> f32 {
        (2.0 * self.drop_height() / 9.81).sqrt()
    }
    fn center(self, t: f32) -> Vec3 {
        let mut p = self.lip.lerp(self.impact, t);
        p.y = if t < 0.0 {
            self.lip.y + (self.lip.z - p.z) * self.approach_grade
        } else {
            self.lip.y - self.drop_height() * t * t
        };
        p
    }
}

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
        "shaders/island_falls.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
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
    fn stream(&mut self, fall: Chute, seed: u32, lane: f32, radius: f32, layer: u32) {
        let (s, broad) = (scatter(seed), layer == 0);
        let (offset, width, seconds, first) = (
            if broad { 0.0 } else { 0.36 + 1.65 * s },
            if broad { 16 } else { 4 },
            fall.flight_seconds(),
            if broad { -1 } else { 0 },
        );
        for j in first..=32 {
            let t = if j < 0 { -0.08 } else { j as f32 / 32.0 };
            let mut mid = fall.center(t);
            let release = (t / 0.18).clamp(0.0, 1.0);
            mid.z += offset * t;
            mid.x +=
                lane * fall.width * (1.0 + 0.31 * t) + (scatter(seed + 1) - 0.5) * t * if broad { 0.0 } else { 1.18 };
            for k in 0..=width {
                let side = 2.0 * k as f32 / width as f32 - 1.0;
                let across = side * radius * (1.0 + t * (0.25 + 0.12 * (s * 15.0 + t * 8.0).sin()));
                let phase = across * 4.1 + s * 13.0;
                let fluting = 0.18 * (phase + 1.6 * t).sin() + 0.081 * (phase * 2.31 - 4.1 * t).cos();
                let mut p = mid + Vec3::X * across;
                p.z += release * (fluting * (0.21 + 0.79 * t) + (k as f32 * 1.3 + s * 20.).sin() * 0.065);
                p.y += fluting * (1.0 - t) * 0.34 * release;
                self.points.push(p.to_array());
                self.uv.push([side, t]);
                self.params.push([s, radius, seconds, layer as f32]);
                if j > first && k > 0 {
                    let (d, b) = (self.points.len() as u16 - 1, self.points.len() as u16 - 1 - (width + 1));
                    self.indices.extend([b - 1, d - 1, b, b, d - 1, d, b, d - 1, b - 1, d, d - 1, b]);
                }
            }
        }
    }

    fn billboard(&mut self, base: Vec3, params: [f32; 4]) {
        let a = self.points.len() as u16;
        for uv in [[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]] {
            self.points.push(base.to_array());
            self.uv.push(uv);
            self.params.push(params);
        }
        self.indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }

    fn particles(&mut self, fall: Chute, seed: u32) {
        for i in 0..310 {
            let key = seed + 151 + 7 * i;
            let base = fall.impact
                + Vec3::new((scatter(key + 1) - 0.5) * fall.width * 1.13, 0.18, 0.37 + 1.1 * scatter(key + 2));
            self.billboard(base, [scatter(key), scatter(key + 3), scatter(key + 4), if i < 38 { 2.0 } else { 3.0 }]);
        }
        let seconds = fall.flight_seconds();
        let drift = (fall.impact - fall.lip) / seconds;
        for i in 0..192 {
            let key = seed + 2500 + 8 * i;
            let (t, side) = (0.065 + 0.52 * scatter(key), 2.0 * scatter(key + 1) - 1.0);
            let lane = side.signum() * (0.48 - 0.48 * (1.0 - side.abs()).powi(2));
            let mut base = fall.center(t);
            base.x += lane * fall.width * (1.0 + 0.25 * t);
            base.z += t * (0.38 + scatter(key + 2));
            let vel = Vec3::new(
                drift.x + lane * (0.7 + 3.1 * scatter(key + 3)),
                -9.81 * seconds * t + 1.35 * scatter(key + 4),
                drift.z + 0.6 + 1.85 * scatter(key + 5),
            );
            self.billboard(base, vel.extend(4.0 + scatter(key + 6)).to_array());
        }
    }

    fn build(fall: Chute, seed: u32) -> Self {
        let mut m = Self::default();
        m.stream(fall, seed, 0., fall.width * 0.49, 0);
        for i in 0..13 {
            let lane = ((i as f32 + 0.28 + 0.44 * scatter(seed + i * 9 + 2)) / 13.0 - 0.5) * 1.09;
            m.stream(fall, seed + 9 * i + 5, lane, fall.width * (0.021 + 0.056 * scatter(seed + i * 9 + 3)), 1);
        }
        m.particles(fall, seed);
        m
    }
}

// The same GPU spray as Mist Falls, scaled to small player-made channels.
// Keep only distinct plunge sites, not every sloping cell of the river.
pub(super) fn spray(impacts: &[Vec3]) -> Option<Mesh> {
    if impacts.is_empty() {
        return None;
    }
    let mut jets = Jets::default();
    for (index, &at) in impacts.iter().take(48).enumerate() {
        for i in 0..36 {
            let seed = 382 + 401 * index as u32 + i * 9;
            let base = at + Vec3::new(scatter(seed) - 0.5, 0.12, scatter(seed + 1) - 0.5) * 0.42;
            jets.billboard(
                base,
                [scatter(seed + 2), scatter(seed + 3), scatter(seed + 4), if i < 12 { 2.25 } else { 3.25 }],
            );
        }
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, jets.points)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, jets.uv)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, jets.params)
            .with_inserted_indices(Indices::U16(jets.indices)),
    )
}

pub(super) fn spawn(world: &mut World, material: Handle<Torrent>) {
    for (index, fall) in CHUTES.into_iter().enumerate() {
        let mut jets = Jets::build(fall, 4701 + index as u32 * 5000);
        let center = fall.impact.lerp(fall.lip, 0.5);
        for p in &mut jets.points {
            *p = (Vec3::from_array(*p) - center).to_array();
        }
        let mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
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
            bevy::camera::visibility::NoAutoAabb,
            bevy::camera::primitives::Aabb::from_min_max(Vec3::splat(-16.0), Vec3::splat(16.0)),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            RuntimeSceneRoot,
        ));
    }
}
