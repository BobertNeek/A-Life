//! Optional in-world armature view. The joints below come directly from
//! the solver that drives the skin. There is no separate preview animation.
use super::*;
use bevy::{
    light::NotShadowCaster,
    mesh::{skinning::SkinnedMesh, Indices, PrimitiveTopology},
};

const PALM: [f32; 4] = [0.21, 0.58, 0.61, 1.];
const BONE: [f32; 4] = [0.98, 0.76, 0.42, 1.];
const THUMB_BONE: [f32; 4] = [0.24, 1., 0.72, 1.];
const PAD: [f32; 4] = [1., 0.32, 0.07, 1.];

#[derive(Default)]
struct Lines {
    vertices: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Lines {
    fn ring(&mut self, center: Vec3, u: Vec3, v: Vec3, color: [f32; 4]) -> u32 {
        let index = self.vertices.len() as u32;
        for i in 0..8 {
            let (s, c) = (std::f32::consts::FRAC_PI_4 * i as f32).sin_cos();
            self.vertices.push((center + c * u + s * v).to_array());
            self.colors.push(color);
        }
        index
    }
    fn join(&mut self, a: u32, b: u32) {
        for i in 0..8 {
            let j = (i + 1) % 8;
            self.indices.extend([a + i, a + j, b + i, b + i, a + j, b + j]);
        }
    }
    fn bone(&mut self, a: Vec3, b: Vec3, radius: f32, color: [f32; 4]) {
        let (u, v) = (b - a).normalize_or(Vec3::Y).any_orthonormal_pair();
        let aa = self.ring(a, u * radius, v * radius, color);
        let bb = self.ring(b, u * radius, v * radius, color);
        self.join(aa, bb);
    }
    fn dot(&mut self, p: Vec3, r: f32, color: [f32; 4]) {
        let mut last = 0;
        for j in -2..=2 {
            let (s, c) = (std::f32::consts::FRAC_PI_4 * j as f32).sin_cos();
            let row = self.ring(p + Vec3::Z * s * r, Vec3::X * c * r, Vec3::Y * c * r, color);
            if j > -2 {
                self.join(last, row);
            }
            last = row;
        }
    }
    fn finish(self) -> Mesh {
        let n = self.vertices.len();
        Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.vertices)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; n])
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_indices(Indices::U32(self.indices))
    }
}

pub(super) fn skeleton(hand: &HandPlayer) -> Mesh {
    let mut wire = Lines::default();
    let wrist = Vec3::ZERO;
    wire.dot(wrist, 0.072, PALM);
    for (i, d) in hand.digits.iter().enumerate() {
        let color = if i == THUMB { THUMB_BONE } else { BONE };
        wire.bone(wrist, d.base, 0.017, PALM);
        if (1..THUMB).contains(&i) {
            wire.bone(hand.digits[i - 1].base, d.base, 0.013, PALM);
        }
        for pair in d.joints.windows(2) {
            wire.bone(pair[0], pair[1], 0.021, color);
            wire.dot(pair[0], 0.044, color);
        }
        wire.dot(d.joints[3], 0.05, if i == 0 || i == THUMB { PAD } else { color });
    }
    wire.bone(hand.digits[THUMB].base, hand.digits[0].base, 0.012, PALM);
    wire.finish()
}

pub(in crate::production_voxel_renderer) fn inspect_skeleton(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut hands: Query<(Entity, &Visibility, &mut HandPlayer), With<GodHand>>,
    mut skin: Query<&mut Visibility, (With<SkinnedMesh>, Without<GodHand>)>,
    children: Query<&Children>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let toggle = keys.just_pressed(KeyCode::KeyH)
        && keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight])
        && keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    for (owner, visibility, mut hand) in &mut hands {
        if *visibility == Visibility::Hidden {
            continue;
        }
        if toggle {
            let show = hand.wire.is_none();
            for e in children.iter_descendants(owner) {
                if let Ok(mut v) = skin.get_mut(e) {
                    *v = if show { Visibility::Hidden } else { Visibility::Inherited };
                }
            }
            if let Some((entity, _)) = hand.wire.take() {
                commands.entity(entity).despawn();
            } else {
                let mesh = meshes.add(skeleton(&hand));
                let material = materials.add(StandardMaterial { unlit: true, cull_mode: None, ..default() });
                let e = commands
                    .spawn((
                        Name::new("Shaper hand • live armature"),
                        ChildOf(owner),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material),
                        crate::terrain_lighting::player_guide_layer(),
                        bevy::camera::visibility::NoFrustumCulling,
                        NotShadowCaster,
                        Pickable::IGNORE,
                    ))
                    .id();
                hand.wire = Some((e, mesh));
            }
        } else if let Some((_, h)) = &hand.wire {
            if let Some(mut mesh) = meshes.get_mut(h) {
                *mesh = skeleton(&hand);
            }
        }
    }
}
