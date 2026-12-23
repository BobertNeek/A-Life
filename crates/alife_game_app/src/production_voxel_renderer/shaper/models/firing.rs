//! Each building owns its temporary materials. All of its child meshes rise
//! through one shared wave, regardless of the GLB's pivots and nested nodes.
use super::*;
use bevy::{
    camera::primitives::Aabb,
    math::Affine3A,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};
use std::collections::HashMap;

type WetClay = ExtendedMaterial<StandardMaterial, Forming>;

#[derive(Asset, TypePath, Clone, AsBindGroup)]
struct Forming {
    #[uniform(100)]
    base: Vec4,
    #[uniform(101)]
    shape: Vec4,
}

impl MaterialExtension for Forming {
    fn vertex_shader() -> ShaderRef {
        "shaders/living_clay.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }
    // A default shadow or depth prepass would show the full dry building
    // through the ground while the vertex shader is pulling it into shape.
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<WetClay>::default());
}

#[derive(Component)]
struct Original(Handle<StandardMaterial>);

#[derive(Default)]
pub(super) struct Batch {
    materials: HashMap<AssetId<StandardMaterial>, Handle<WetClay>>,
    height: f32,
    slip: Option<(Entity, Handle<Mesh>, f32)>,
}

impl Batch {
    pub(super) fn shape(&mut self, world: &mut World, root: Entity, tf: Transform, p: &Piece, t: f32) -> f32 {
        // The scene and the finer thatch can stream in on different frames.
        let mut queue = vec![(root, tf.compute_affine())];
        let mut i = 0;
        self.roll_clay(world, root, p, t);
        let mut height = 0f32;
        while i < queue.len() {
            let (e, model) = queue[i];
            i += 1;
            if self.slip.as_ref().is_some_and(|s| s.0 == e) {
                continue;
            }
            if let Some(children) = world.get::<Children>(e) {
                queue.extend(children.iter().map(|child| {
                    let local = world.get::<Transform>(child).map_or(Affine3A::IDENTITY, Transform::compute_affine);
                    (child, model * local)
                }));
            }
            if t >= 1. {
                if let Some(orig) = world.entity_mut(e).take::<Original>() {
                    world.entity_mut(e).remove::<MeshMaterial3d<WetClay>>().insert(MeshMaterial3d(orig.0));
                }
                continue;
            }
            if let Some(bounds) = world.get::<Aabb>(e) {
                let y = model.matrix3.row(1);
                let top = model.transform_point3a(bounds.center).y + y.abs().dot(bounds.half_extents);
                height = height.max(top - tf.translation.y);
            }
            let Some(original) = world.get::<MeshMaterial3d<StandardMaterial>>(e).cloned() else { continue };
            let id = original.0.id();
            let wet = if let Some(mat) = self.materials.get(&id) {
                mat.clone()
            } else {
                let Some(base) = world.resource::<Assets<StandardMaterial>>().get(id).cloned() else { continue };
                let mat = world
                    .resource_mut::<Assets<WetClay>>()
                    .add(WetClay { base, extension: Forming { base: Vec4::ZERO, shape: Vec4::ZERO } });
                self.materials.insert(id, mat.clone());
                mat
            };
            world
                .entity_mut(e)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((Original(original.0), MeshMaterial3d(wet)));
        }
        if t >= 1. {
            return 0.;
        }
        let [w, d] = p.extent();
        if height > 0. {
            self.height = height;
        }
        let span = if self.height > 0. { self.height } else { w.min(d) * 1.5 };
        let base = tf.translation.extend(t);
        let shape = Vec4::new(w, d, span.max(0.08), p.yaw);
        let mut materials = world.resource_mut::<Assets<WetClay>>();
        for h in self.materials.values() {
            if materials.get(h).is_some_and(|m| m.extension.base != base || m.extension.shape != shape) {
                materials.get_mut(h).unwrap().extension = Forming { base, shape };
            }
        }
        span
    }

    fn roll_clay(&mut self, world: &mut World, root: Entity, p: &Piece, t: f32) {
        if t >= 0.84 || p.kind == "wooden_bridge" {
            if let Some((e, _, _)) = self.slip.take() {
                let _ = world.despawn(e);
            }
            return;
        }
        // Reuse one small mesh. The unfired coils are rooted at ground level,
        // swell as the first courses pull up, then sink back into the soil.
        let [w, d] = p.extent().map(|x| x / p.scale);
        if let Some((_, h, previous)) = self.slip.as_mut() {
            if *previous != t {
                if let Some(mut mesh) = world.resource_mut::<Assets<Mesh>>().get_mut(&*h) {
                    *mesh = clay_foot(w, d, t);
                }
                *previous = t;
            }
            return;
        }
        let mesh = world.resource_mut::<Assets<Mesh>>().add(clay_foot(w, d, t));
        let mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            perceptual_roughness: 0.45,
            reflectance: 0.31,
            ..default()
        });
        let e = world
            .spawn((
                ChildOf(root),
                Mesh3d(mesh.clone()),
                MeshMaterial3d(mat),
                bevy::camera::visibility::NoFrustumCulling,
                NotShadowCaster,
                Pickable::IGNORE,
            ))
            .id();
        self.slip = Some((e, mesh, t));
    }
}

fn clay_foot(w: f32, d: f32, t: f32) -> Mesh {
    use std::f32::consts::TAU;
    const N: u32 = 72;
    const R: u32 = 12;
    let mut points = vec![[0., 0.025, 0.]];
    let mut tint = vec![[0.21, 0.042, 0.016, 1.]];
    let mut ids = Vec::with_capacity((N * R * 6) as usize);
    let lift = (1. - (t / 0.84).powi(4)).max(0.) * w.min(d).clamp(0.4, 2.1);
    let reach = 0.32 + 0.86 * (1. - (1. - t / 0.23).max(0.).powi(3));
    let firing = ((t - 0.6) / 0.24).clamp(0., 1.);
    for j in 0..R {
        let r = (j + 1) as f32 / R as f32;
        for i in 0..N {
            let a = TAU * i as f32 / N as f32;
            let (z, x) = a.sin_cos();
            let wobble = (a * 4.0 + 9. * t).sin() * (a * 3.0 - 11. * t).cos();
            let phase = (r * TAU * 2.65 - 28. * t + 0.77 * wobble).sin();
            let ridge = (-((r - 0.84 + 0.052 * wobble) * 8.0).powi(2)).exp();
            let bead = (1. - (5.0 * a - 22. * t).cos()).powi(2) * 0.25;
            let roll = (0.07 + 0.055 * phase) * (1. - r * r) + ridge * (0.06 + bead * 0.115);
            let h = roll * lift - (0.025 + 0.19 * firing) * r.powi(8) - 0.06 * firing;
            let radius = reach * r * (1. + 0.042 * wobble) / (x.powi(6) + z.powi(6)).powf(1. / 6.);
            points.push([w * x * radius, h, d * z * radius]);
            let warm = (0.3 + 0.32 * phase + 0.75 * bead) * ridge * (0.42 + firing * 3.4);
            let slip = 0.72 + 0.25 * phase + 0.09 * wobble;
            tint.push([0.32 * slip + warm, 0.084 * slip + 0.32 * warm, 0.031 * slip + 0.053 * warm, 1.]);
            let b = 1 + j * N + i;
            let c = 1 + j * N + (i + 1) % N;
            if j == 0 {
                ids.extend([0, c, b]);
            } else {
                ids.extend([b - N, c - N, c, b - N, c, b]);
            }
        }
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, points)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, tint)
        .with_inserted_indices(Indices::U32(ids));
    mesh.compute_area_weighted_normals();
    mesh
}
