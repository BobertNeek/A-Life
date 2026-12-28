//! Rest-space bones. Every palette entry maps a point from the original
//! creature-local mesh to its current position. All bones are siblings and
//! the inverse bind poses are identity, including for asymmetric creatures.
use super::*;
use bevy::{
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
};
use ferracotta_core::{EndEffectorKind, SolvedLimbPose};

#[derive(Resource, Default)]
pub(super) struct Bindings(HashMap<usize, Handle<SkinnedMeshInverseBindposes>>);

#[derive(Clone)]
pub(super) struct Skin {
    pub bones: SkinnedMesh,
    pub ground: Option<Arc<ferracotta_core::rig::GroundSurface>>,
    pub bounds: Aabb,
    rest: Vec<Vec3>,
    pub sockets: Vec<Vec3>,
    tip: Option<EndEffectorKind>,
    pub flat_foot: bool,
    pub radius: f32,
    pub tip_rotation: Quat,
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
        let count = points.len() + if tip == Some(EndEffectorKind::Hand) { 2 } else { 0 };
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
        Self {
            bones,
            ground: None,
            bounds,
            rest: points,
            tip,
            sockets: Vec::new(),
            flat_foot: false,
            radius: 0.,
            tip_rotation: Quat::IDENTITY,
        }
    }

    pub fn authored_palette(
        &self,
        rig: &ferracotta_core::rig::Rig,
        driver: &CreatureAnimationDriver,
        playback: Option<&super::RigPlayback>,
        lid_step: u8,
    ) -> Vec<ferracotta_core::rig::Transform> {
        let rest: Vec<_> = self.rest.iter().map(|p| p.to_array()).collect();
        let grip = if driver.activity == AnimationActivity::Interacting { driver.grip.max(0.8) } else { driver.grip };
        playback.and_then(|p| rig.clip_palette(&rest, &p.name, p.seconds)).unwrap_or_else(|| {
            let fit = self.ground.as_ref().map(|surface| surface.walk_fit()).unwrap_or_default();
            rig.fitted_palette(&rest, driver.activity, driver.time_sec, grip, f32::from(lid_step) * 0.1, fit)
        })
    }
    pub fn authored(&self, palette: &[ferracotta_core::rig::Transform], transforms: &mut Query<&mut Transform>) {
        for (joint, pose) in self.bones.joints.iter().zip(palette) {
            if let Ok(mut tf) = transforms.get_mut(*joint) {
                tf.set_if_neq(
                    Transform::from_translation(Vec3::from_array(pose.translation))
                        .with_rotation(Quat::from_array(pose.rotation)),
                );
            }
        }
    }

    pub fn spine(&self, pose: &SolvedCreaturePose, transforms: &mut Query<&mut Transform>) {
        for ((e, p), bind) in self.bones.joints.iter().zip(&pose.spine_positions).zip(&self.rest) {
            if let Ok(mut tf) = transforms.get_mut(*e) {
                tf.set_if_neq(Transform::from_translation(Vec3::from_array(*p) - *bind));
            }
        }
    }

    pub fn pivots(&self, pose: &SolvedCreaturePose, transforms: &mut Query<&mut Transform>) {
        for (i, (limb, rest_dir)) in pose.limbs.iter().zip(&self.sockets).enumerate() {
            let j = i + pose.spine_positions.len();
            let Some(&joint) = self.bones.joints.get(j) else { continue };
            let p = Vec3::from_array(limb.joints[0]);
            let dir = (Vec3::from_array(limb.joints[1]) - p).normalize_or(*rest_dir);
            let r = Quat::from_rotation_arc(*rest_dir, dir);
            if let Ok(mut tf) = transforms.get_mut(joint) {
                tf.set_if_neq(Transform::from_translation(p - r * self.rest[j]).with_rotation(r));
            }
        }
    }

    pub fn limb(
        &self,
        limb: &SolvedLimbPose,
        driver: &CreatureAnimationDriver,
        foot_rotation: Quat,
        transforms: &mut Query<&mut Transform>,
    ) {
        let n = self.rest.len();
        if n != limb.joints.len() || n < 2 {
            return;
        }
        let at = |i| Vec3::from_array(limb.joints[i]);
        let mut last = Quat::IDENTITY;
        for (i, &entity) in self.bones.joints.iter().take(n).enumerate() {
            let a = self.rest[i];
            let p = at(i);
            let r = if i + 1 < n {
                let bind = (self.rest[i + 1] - a).normalize_or(Vec3::NEG_Y);
                let axis = (at(i + 1) - p).normalize_or(bind);
                if self.tip == Some(EndEffectorKind::Hand) && i + 2 == n {
                    // Reconstruct the hand's thumb direction in each pose
                    // instead of flipping the palm at a vertical forearm.
                    let side = if self.rest[n - 1].x < 0. { -1. } else { 1. };
                    palm_frame(axis, side) * palm_frame(bind, side).inverse()
                } else {
                    Quat::from_rotation_arc(bind, axis)
                }
            } else if self.tip == Some(EndEffectorKind::Hand) {
                let dir = (p - at(i - 1)).normalize_or(Vec3::NEG_Y);
                let side = if self.rest[n - 1].x < 0. { -1. } else { 1. };
                wrist_rotation(dir, side, driver.activity) * last
            } else if self.flat_foot || matches!(self.tip, Some(EndEffectorKind::Paw | EndEffectorKind::Hoof)) {
                foot_rotation
            } else {
                last
            };
            last = r;
            let rotation = r;
            if let Ok(mut tf) = transforms.get_mut(entity) {
                tf.set_if_neq(Transform::from_translation(p - rotation * a).with_rotation(rotation));
            }
        }
        if self.tip == Some(EndEffectorKind::Hand) {
            let wrist = self.rest[n - 1];
            let dir = (wrist - self.rest[n - 2]).normalize_or(Vec3::NEG_Y);
            let side = if wrist.x < 0. { -1. } else { 1. };
            let axis = self.tip_rotation * (palm_frame(dir, side) * Vec3::X) * side;
            let dir = self.tip_rotation * dir;
            let hold = if driver.activity == AnimationActivity::Interacting { 0.72 } else { 0. };
            let grip = driver.grip.clamp(0., 1.).max(hold);
            let mut rotation = last;
            let mut origin = at(n - 1) - last * wrist;
            for (slot, travel, angle) in [(n, 1.04, 0.86), (n + 1, 1.82, 0.98)] {
                let pivot = wrist + dir * self.radius * travel;
                let target = origin + rotation * pivot;
                rotation *= Quat::from_axis_angle(axis, grip * angle);
                origin = target - rotation * pivot;
                if let Ok(mut tf) = transforms.get_mut(self.bones.joints[slot]) {
                    tf.set_if_neq(Transform::from_translation(origin).with_rotation(rotation));
                }
            }
        }
    }
}

fn wrist_rotation(dir: Vec3, side: f32, activity: AnimationActivity) -> Quat {
    if matches!(activity, AnimationActivity::Interacting | AnimationActivity::Inspecting) {
        Quat::from_axis_angle(dir, side * (std::f32::consts::PI - ferracotta_core::mesher::HAND_REST_ROLL))
    } else {
        Quat::IDENTITY
    }
}

fn palm_frame(dir: Vec3, side: f32) -> Quat {
    let (thumb, _) = ferracotta_core::mesher::hand_axes(dir.to_array(), side);
    let x = Vec3::from_array(thumb);
    Quat::from_mat3(&Mat3::from_cols(x, dir.cross(x), dir)).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferracotta_core::rig::{apply, Change, Primitive};

    #[test]
    fn authored_rig_flexes_descendants_in_bevy_without_moving_siblings() {
        let mut bp = CreatureBlueprint::preset_blank();
        apply(&mut bp, &Change::New { shape: Primitive::Ball }).unwrap();
        for (name, parent, position) in [
            ("Elbow", "Root", [0.5, 0.5, 0.]),
            ("Wrist", "Elbow", [0.9, 0.5, 0.]),
            ("Sibling", "Root", [-0.5, 0.5, 0.]),
        ] {
            apply(
                &mut bp,
                &Change::Add {
                    name: name.into(),
                    parent: parent.into(),
                    position,
                    radius: 0.08,
                    grow: true,
                    weld: false,
                },
            )
            .unwrap();
        }
        apply(&mut bp, &Change::Flex { bone: "Elbow".into(), degrees: [0., 0., 90.] }).unwrap();
        apply(&mut bp, &Change::Key { name: "Lift".into(), time: 1. }).unwrap();
        apply(&mut bp, &Change::Eyelids { name: Some("Lift".into()) }).unwrap();
        let mut app = super::super::tests::app();
        let actor = app
            .world_mut()
            .spawn((
                CreatureBlueprintComponent::new(bp),
                RenderTier::Near,
                CreatureAnimationDriver { paused: true, grip: 0., ..default() },
            ))
            .id();
        app.update();
        let w = app.world();
        let body = w.get::<CreatureVisualRig>(actor).unwrap().body_entity;
        let joints = w.get::<SkinnedMesh>(body).unwrap().joints.clone();
        assert_eq!(joints.len(), 4);
        let mesh = w.resource::<Assets<Mesh>>().get(&w.get::<Mesh3d>(body).unwrap().0).unwrap();
        assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX));
        assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT));
        let wrist = Vec3::new(0.9, 0.5, 0.);
        let bent = Vec3::new(0.5, 0.9, 0.);
        let point = |w: &World, i: usize| w.get::<Transform>(joints[i]).unwrap().transform_point(wrist);
        assert!(point(w, 2).distance(wrist) < 0.0001);
        app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().grip = 1.;
        app.update();
        assert!(point(app.world(), 2).distance(bent) < 0.0001);
        assert!(point(app.world(), 3).distance(wrist) < 0.0001);
        app.world_mut().entity_mut(actor).insert(crate::runtime::RigPlayback { name: "Lift".into(), seconds: 0. });
        app.update();
        assert!(point(app.world(), 2).distance(wrist) < 0.0001);
        app.world_mut().get_mut::<crate::runtime::RigPlayback>(actor).unwrap().seconds = 0.5;
        app.update();
        let halfway = Vec3::new(0.7828427, 0.7828427, 0.);
        assert!(point(app.world(), 2).distance(halfway) < 0.0001);
        app.world_mut().entity_mut(actor).remove::<crate::runtime::RigPlayback>();
        app.update();
        assert!(point(app.world(), 2).distance(bent) < 0.0001);
        // A bound joint can respond to an expression without a grip or clip preview.
        let mut driver = app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap();
        driver.grip = 0.;
        driver.time_sec = 2.39;
        app.update();
        assert!(point(app.world(), 2).distance(bent) < 0.0001);
        app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().time_sec = 3.;
        app.update();
        assert!(point(app.world(), 2).distance(wrist) < 0.0001);
        assert_eq!(app.world().get::<SkinnedMesh>(body).unwrap().joints, joints);
    }
}
