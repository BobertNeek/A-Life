//! Pose the static wildlife GLBs with small, shared, GPU-skinned rigs.
//! All joints are siblings. Their transforms pivot around mesh-space rest
//! landmarks, so every inverse bind matrix is the identity.
use super::{gait::Sample, pelage, Fvr03ProductionVoxelCamera, WildlifeActor};
use alife_world::WildlifeKind::{self, *};
use bevy::{
    camera::{
        primitives::{Aabb, MeshAabb},
        visibility::NoAutoAabb,
    },
    ecs::system::SystemParam,
    mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
    prelude::*,
};
use std::collections::BTreeMap;

#[derive(Component)]
struct Joint;

struct Skin {
    mesh: Handle<Mesh>,
    bounds: Aabb,
    material: Handle<StandardMaterial>,
    bind: Handle<SkinnedMeshInverseBindposes>,
}

#[derive(SystemParam)]
pub(crate) struct Motion<'w, 's> {
    hierarchy: Query<'w, 's, &'static Children>,
    geometry: Query<'w, 's, (&'static Mesh3d, &'static MeshMaterial3d<StandardMaterial>)>,
    joints: Query<
        'w,
        's,
        &'static mut Transform,
        (
            With<Joint>,
            Without<WildlifeActor>,
            Without<Fvr03ProductionVoxelCamera>,
        ),
    >,
    meshes: Option<ResMut<'w, Assets<Mesh>>>,
    materials: Option<ResMut<'w, Assets<StandardMaterial>>>,
    binds: Option<ResMut<'w, Assets<SkinnedMeshInverseBindposes>>>,
    cache: Local<'s, BTreeMap<&'static str, Skin>>,
}

impl Motion<'_, '_> {
    pub(super) fn animate(
        &mut self,
        commands: &mut Commands,
        root: Entity,
        actor: &mut WildlifeActor,
        tick: f32,
        sample: Sample,
    ) {
        let kind = actor.target.kind;
        let count = match kind {
            MossTortoise | PondFrog | DewBeetle | TideCrab | MeadowHopper => 5,
            MeadowBunny => 8,
            RiverOtter => 7,
            BristleBoar => 6,
            CoastalGull | ForestSongbird | SunButterfly | ReedDragonfly => 5,
            _ => return,
        };
        let pose = |i| transform(kind, i, tick, actor.id, sample);
        if !actor.joints.is_empty() {
            for (i, &joint) in actor.joints.iter().enumerate().skip(1) {
                let Ok(mut local) = self.joints.get_mut(joint) else {
                    // Scene asset was reloaded. Rebind the new primitive next frame.
                    actor.joints.clear();
                    return;
                };
                local.set_if_neq(pose(i));
            }
            return;
        }
        // Scene spawning is asynchronous. These GLBs each have one primitive.
        let Some((entity, (mesh, material))) = self
            .hierarchy
            .iter_descendants(root)
            .find_map(|e| self.geometry.get(e).ok().map(|geometry| (e, geometry)))
        else {
            return;
        };
        if !self.cache.contains_key(actor.model) {
            let (Some(meshes), Some(materials), Some(binds)) =
                (&mut self.meshes, &mut self.materials, &mut self.binds)
            else {
                return;
            };
            let Some(source) = meshes.get(&mesh.0) else {
                return;
            };
            let Some(mut surface) = materials.get(&material.0).cloned() else {
                return;
            };
            let Some(body) = pelage::build(source, kind) else {
                return;
            };
            // Rest bounds miss the full wingbeat and the otter's tail sweep.
            let Some(mut bounds) = body.compute_aabb() else {
                return;
            };
            let reach = match kind {
                CoastalGull | RiverOtter => 0.56,
                ForestSongbird | BristleBoar => 0.23,
                MeadowBunny => 0.17,
                _ => 0.1,
            };
            bounds.half_extents += bevy::math::Vec3A::splat(reach);
            if kind == RiverOtter {
                // The authored wet coat has 0.32 perceptual roughness. Keep
                // the normal/occlusion maps but soften its bright copper glare.
                surface.reflectance = 0.34;
                // Factor is applied before clamping. The atlas spans 46..192
                // in green, bringing fur to 0.42 and retaining wet eyes.
                surface.perceptual_roughness = 1.32;
            }
            self.cache.insert(
                actor.model,
                Skin {
                    mesh: meshes.add(body),
                    bounds,
                    material: materials.add(surface),
                    bind: binds.add(SkinnedMeshInverseBindposes::from(vec![
                        Mat4::IDENTITY;
                        count
                    ])),
                },
            );
        }
        let skin = &self.cache[actor.model];
        actor.joints = (0..count)
            .map(|i| commands.spawn((Joint, pose(i), ChildOf(entity))).id())
            .collect();
        commands.entity(entity).insert((
            Mesh3d(skin.mesh.clone()),
            NoAutoAabb,
            skin.bounds,
            MeshMaterial3d(skin.material.clone()),
            SkinnedMesh {
                inverse_bindposes: skin.bind.clone(),
                joints: actor.joints.clone(),
            },
        ));
    }
}

fn pivot(at: Vec3, rotation: Quat) -> Transform {
    Transform::from_translation(at - rotation * at).with_rotation(rotation)
}

fn transform(kind: WildlifeKind, i: usize, tick: f32, id: u16, sample: Sample) -> Transform {
    if i == 0 {
        return Transform::IDENTITY;
    }
    let t = tick * 0.05;
    let swim = sample.swim;
    let phase = f32::from(id) * 1.37;
    let side = if i % 2 == 1 { 1. } else { -1. };
    let stride = t * 19. + phase;
    let hop = t * 7.;
    match kind {
        CoastalGull | ForestSongbird => {
            let gull = kind == CoastalGull;
            let (height, reach, wrist, beat, effort) = if gull {
                // Straighten the long handwing on the glide.
                (
                    0.106,
                    0.055,
                    Vec3::new(-0.08, 0.22, side * 0.46),
                    12. * t + phase,
                    smooth(-0.28, 0.48, (1.46 * t + phase).sin()),
                )
            } else {
                (
                    0.079,
                    0.035,
                    Vec3::new(0.02, 0.095, side * 0.133),
                    27. * t + phase,
                    1.,
                )
            };
            let stroke = if gull {
                beat.sin() * effort * 0.55 - 0.09
            } else {
                beat.sin() * 0.81
            };
            let shoulder = pivot(
                Vec3::new(0., height, side * reach),
                Quat::from_rotation_x(-side * stroke),
            );
            if i <= 2 {
                return shoulder;
            }
            // The primaries trail the wrist on the recovery stroke. These
            // joints are siblings, so carry the shoulder rotation through.
            let flex = effort * beat.cos() * if gull { 0.23 } else { 0.37 };
            shoulder * pivot(wrist, Quat::from_rotation_x(side * flex))
        }
        SunButterfly | ReedDragonfly => {
            // Butterfly hindwings follow the forewings closely. Dragonflies
            // row with two independent pairs of wings on the same thorax.
            let (height, reach, stroke) = if kind == SunButterfly {
                let beat = 22. * t + phase - if i > 2 { 0.19 } else { 0. };
                (0.027, 0.004, beat.sin() * 0.69 + 0.04)
            } else {
                let beat = 35. * t + phase - if i > 2 { 1.92 } else { 0. };
                (0.045, 0.005, beat.sin() * 0.27)
            };
            pivot(
                Vec3::new(0., height, side * reach),
                Quat::from_rotation_x(-side * stroke),
            )
        }
        MossTortoise | PondFrog | DewBeetle | TideCrab | MeadowHopper => sample.foot(kind, i - 1),
        MeadowBunny if i >= 6 => {
            let listen = smooth(0.66, 1., (t * 3.4 + phase + side).sin());
            let turn = 0.10 * (hop - 0.7).sin() - listen * 0.39;
            let ear = pivot(
                Vec3::new(-0.166, 0.35, side * 0.06),
                Quat::from_rotation_z(turn) * Quat::from_rotation_x(side * listen * 0.24),
            );
            transform(kind, 1, tick, id, sample) * ear
        }
        RiverOtter if i == 6 => {
            let sweep = (7. * t + phase).sin() * (0.15 + swim * 0.34);
            pivot(
                Vec3::new(0.42, 0.23, 0.),
                Quat::from_rotation_y(sweep)
                    * Quat::from_rotation_z(swim * (0.33 + 0.19 * (9. * t + phase).sin())),
            )
        }
        _ if i == 1 => {
            let (neck, nod) = match kind {
                MeadowBunny => (Vec3::new(-0.085, 0.205, 0.), -0.115 * hop.cos()),
                RiverOtter => (Vec3::new(-0.23, 0.3, 0.), 0.063 * stride.sin() - 0.1 * swim),
                _ => (Vec3::new(-0.42, 0.61, 0.), 0.08 * (t * 4. + phase).sin()),
            };
            let glance = 0.15 * (2.8 * t + phase).sin() * (1.25 * t + phase).cos();
            pivot(
                neck,
                Quat::from_rotation_y(glance) * Quat::from_rotation_z(nod),
            )
        }
        _ => {
            let front = i < 4;
            let diagonal = if front { side } else { -side };
            let planted = sample.foot(kind, i - 2);
            let (x, y, swing, blend) = match kind {
                MeadowBunny => (
                    if front { -0.087 } else { 0.148 },
                    0.09,
                    if front { -0.49 } else { 0.61 },
                    sample.leap,
                ),
                RiverOtter => (
                    if front { -0.24 } else { 0.30 },
                    0.24,
                    0.57 * diagonal * stride.sin() + 0.64,
                    swim,
                ),
                _ => return planted,
            };
            let mut step = pivot(Vec3::new(x, y, 0.), Quat::from_rotation_z(swing * blend));
            step.translation += planted.translation * (1. - blend);
            step
        }
    }
}

pub(super) fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

// Base / moving joint and its influence. UV tile numbers refer to the
// respective wildlife GLBs' field colour atlases, not vertex ordering.
pub(super) fn weights(kind: WildlifeKind, p: Vec3, tile: u16) -> (u16, u16, f32) {
    let right = u16::from(p.z > 0.);
    let leg = |split: f32| 2 + right + 2 * u16::from(p.x > split);
    let pair = |other: bool, weight| (0, 1 + right + 2 * u16::from(other), weight);
    let span = p.z.abs();
    match kind {
        // Keep the carapace and belly fixed. Only the lower limbs reach
        // this far out to the sides and below the shell or flank.
        MossTortoise => pair(
            p.x > 0.,
            smooth(0.16, 0.065, p.y) * smooth(0.14, 0.218, span),
        ),
        PondFrog => pair(
            p.x > 0.,
            smooth(0.046, 0.013, p.y) * smooth(0.04, 0.066, span),
        ),
        MeadowHopper if p.x > 0. => {
            pair(true, smooth(0.082, 0.012, p.y) * smooth(0.018, 0.031, span))
        }
        MeadowHopper => pair(false, smooth(0.037, 0.009, p.y)),
        // The beetle walks on alternating tripods. The crab's four legs
        // fan out past the edge of each side of its shell in X order.
        DewBeetle => pair(
            (-0.023..0.016).contains(&p.x),
            smooth(0.024, 0.006, p.y) * smooth(0.024, 0.045, span),
        ),
        TideCrab if p.x > -0.029 => pair(
            (0.010..0.050).contains(&p.x) || p.x > 0.089,
            smooth(0.111, 0.156, span),
        ),
        CoastalGull if p.z.abs() > 0.36 => (2 - right, 4 - right, smooth(0.36, 0.57, p.z.abs())),
        CoastalGull => (0, 2 - right, smooth(0.085, 0.19, p.z.abs())),
        ForestSongbird if p.z.abs() > 0.10 => (2 - right, 4 - right, smooth(0.10, 0.17, p.z.abs())),
        ForestSongbird => (0, 2 - right, smooth(0.057, 0.08, p.z.abs())),
        SunButterfly if tile == 4 => (0, 4 - right, 1.),
        ReedDragonfly if tile == 5 => (0, 4 - right, 1.),
        SunButterfly | ReedDragonfly if matches!(tile, 4 | 5) => (0, 2 - right, 1.),
        // The underside of the first tail ring sits slightly forward of the
        // hind knees. Keep the entire ring on the pelvis during a paddle.
        RiverOtter if tile == 1 && (p.x > 0.41 || p.x > 0.39 && p.z.abs() < 0.10) => {
            (0, 6, smooth(0.42, 0.76, p.x))
        }
        RiverOtter if matches!(tile, 1 | 2) && p.y < 0.30 => (0, leg(0.), smooth(0.27, 0.10, p.y)),
        RiverOtter => (0, 1, smooth(-0.14, -0.35, p.x)),
        MeadowBunny if p.y > 0.355 => (1, 6 + right, smooth(0.38, 0.45, p.y)),
        // Swing from the ankle, leaving the haunch above it in place. The
        // hind toes reach forward to x=-0.032, just behind the foreleg.
        MeadowBunny if p.y < 0.105 => (
            0,
            leg(-0.04),
            smooth(0.105, 0.038, p.y) * smooth(0.022, 0.063, p.z.abs()),
        ),
        MeadowBunny => (0, 1, smooth(-0.04, -0.145, p.x)),
        // The forward hoof reaches x=-0.553. Include the full charcoal toe,
        // otherwise the front ring of the hoof moves with the snout.
        BristleBoar if p.y < 0.31 && (tile == 5 || p.x > -0.54) => {
            (0, leg(0.), smooth(0.31, 0.14, p.y))
        }
        BristleBoar => (0, 1, smooth(-0.27, -0.55, p.x)),
        _ => (0, 0, 0.),
    }
}
