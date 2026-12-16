//! Rest-space bones. Every palette entry maps a point from the original
//! creature-local mesh to its current position. All bones are siblings and
//! the inverse bind poses are identity, including for asymmetric creatures.
use super::*;
use bevy::{
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
};
use creature_forge_core::{EndEffectorKind, SolvedLimbPose};

#[derive(Resource, Default)]
pub(super) struct Bindings(HashMap<usize, Handle<SkinnedMeshInverseBindposes>>);

pub(super) struct Skin {
    pub bones: SkinnedMesh,
    pub bounds: Aabb,
    rest: Vec<Vec3>,
    tip: Option<EndEffectorKind>,
}

impl Skin {
    pub fn bind(
        mut previous: Option<Skin>,
        parent: Entity,
        points: Vec<Vec3>,
        tip: Option<EndEffectorKind>,
        commands: &mut Commands,
        bindings: &mut Bindings,
        assets: &mut Assets<SkinnedMeshInverseBindposes>,
    ) -> Self {
        let count = points.len();
        let mut joints = previous.take().map(|s| s.bones.joints).unwrap_or_default();
        while joints.len() > count {
            if let Some(j) = joints.pop() {
                commands.entity(j).despawn();
            }
        }
        while joints.len() < count {
            joints.push(commands.spawn((Transform::default(), ChildOf(parent))).id());
        }
        let inverse_bindposes = bindings
            .0
            .entry(count)
            .or_insert_with(|| assets.add(SkinnedMeshInverseBindposes::from(vec![Mat4::IDENTITY; count])))
            .clone();
        let bones = SkinnedMesh { joints, inverse_bindposes };
        // Limb tips can sweep a large arc outside their bind pose. Include
        // all poses in the bounds so visibility never clips a waving hand.
        let bounds = if tip.is_some() {
            let reach = points.windows(2).map(|p| p[0].distance(p[1])).sum::<f32>() + 1.6;
            Aabb { center: points[0].into(), half_extents: Vec3::splat(reach).into() }
        } else {
            let lo = points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
            let hi = points.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
            Aabb::from_min_max(lo - Vec3::splat(2.6), hi + Vec3::splat(2.6))
        };
        commands.entity(parent).insert((bones.clone(), NoAutoAabb, bounds));
        Self { bones, bounds, rest: points, tip }
    }

    pub fn spine(&self, pose: &SolvedCreaturePose, transforms: &mut Query<&mut Transform>) {
        for ((e, p), bind) in self.bones.joints.iter().zip(&pose.spine_positions).zip(&self.rest) {
            if let Ok(mut tf) = transforms.get_mut(*e) {
                tf.set_if_neq(Transform::from_translation(Vec3::from_array(*p) - *bind));
            }
        }
    }

    pub fn limb(
        &self,
        limb: &SolvedLimbPose,
        driver: &CreatureAnimationDriver,
        transforms: &mut Query<&mut Transform>,
    ) {
        let n = self.rest.len();
        if n != limb.joints.len() || n < 2 {
            return;
        }
        let at = |i| Vec3::from_array(limb.joints[i]);
        let mut last = Quat::IDENTITY;
        for (i, &entity) in self.bones.joints.iter().enumerate() {
            let a = self.rest[i];
            let p = at(i);
            let r = if i + 1 < n {
                let bind = (self.rest[i + 1] - a).normalize_or(Vec3::NEG_Y);
                let axis = (at(i + 1) - p).normalize_or(bind);
                if self.tip == Some(EndEffectorKind::Hand) && i + 2 == n {
                    // Reconstruct the hand's thumb direction in each pose
                    // instead of flipping the palm at a vertical forearm.
                    let side = self.rest[n - 1].x.signum();
                    palm_frame(axis, side) * palm_frame(bind, side).inverse()
                } else {
                    Quat::from_rotation_arc(bind, axis)
                }
            } else if matches!(self.tip, Some(EndEffectorKind::Paw | EndEffectorKind::Hoof)) {
                driver.foot_rotation
            } else {
                last
            };
            last = r;
            let curl = if i + 1 == n
                && self.tip == Some(EndEffectorKind::Hand)
                && driver.activity == AnimationActivity::Interacting
            {
                Quat::from_rotation_x(0.38 * driver.grip.clamp(0., 1.))
            } else {
                Quat::IDENTITY
            };
            let rotation = r * curl;
            if let Ok(mut tf) = transforms.get_mut(entity) {
                tf.set_if_neq(Transform::from_translation(p - rotation * a).with_rotation(rotation));
            }
        }
    }
}

fn palm_frame(dir: Vec3, side: f32) -> Quat {
    let hint = Vec3::new(-side, 0., -0.10);
    let x = (hint - dir * dir.dot(hint)).normalize_or(dir.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, dir.cross(x), dir)).normalize()
}
