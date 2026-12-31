//! Live skeletal control of the Shaper's fingers. Read the local rotations
//! of the five authored rest poses once. The armature, contact and animated
//! wireframe all use the same fixed-length chains, in hand-local 3D space.
use super::*;
use bevy::gltf::gltf::{self, animation::util::ReadOutputs};

mod wire;
pub(in crate::production_voxel_renderer) use wire::inspect_skeleton;

const DIGITS: [&str; 5] = ["Index", "Middle", "Ring", "Little", "Thumb"];
const POSES: [&str; 5] = ["Hover", "Point", "Grab", "Carry", "Release"];
const THUMB: usize = 4;
/// Radius in the authored Carry pose, in unscaled hand space.
pub(super) const CARRY_RADIUS: f32 = 0.30;
type Rotations = [Quat; 3];

// Near parallel, a rounded dot product can report no rotation while the
// cross product still has a measurable direction. Keep that small turn
// through the end of a grip. The other hemisphere needs the antipodal case.
fn align_axis(current: Vec3, target: Vec3) -> Quat {
    let dot = current.dot(target);
    if dot > 0. {
        Quat::from_vec4(current.cross(target).extend(1. + dot)).normalize()
    } else {
        Quat::from_rotation_arc(current, target)
    }
}

#[derive(Clone, Copy)]
struct Finger {
    bones: [Entity; 3],
    base: Vec3,
    lengths: [f32; 3],
    poses: [Rotations; 5],
    local: Rotations,
    from: Rotations,
    joints: [Vec3; 4],
}

impl Finger {
    fn forward(&self, rotations: Rotations) -> [Vec3; 4] {
        let mut p = [self.base; 4];
        let mut q = Quat::IDENTITY;
        for i in 0..3 {
            q *= rotations[i];
            p[i + 1] = p[i] + (q * Vec3::Y) * self.lengths[i];
        }
        p
    }

    /// Solve the two long bones around the final phalanx. Keep the approach
    /// of the pad, the bend plane and the nail roll from the two authored grips.
    fn reach(&self, pose: Rotations, target: Vec3) -> Rotations {
        let [base, knuckle, distal, tip] = self.forward(pose);
        let end = target + (distal - tip);
        let chord = end - base;
        let d = chord.length();
        let [a, b, _] = self.lengths;
        if d <= (a - b).abs() || d >= a + b {
            // A changed asset must never stretch a bone or produce a NaN.
            return pose;
        }
        let axis = chord / d;
        let pole = (knuckle - base).reject_from_normalized(axis).normalize_or(axis.any_orthonormal_vector());
        let along = (d * d + a * a - b * b) / (2. * d);
        let bend = base + axis * along + pole * (a * a - along * along).max(0.).sqrt();
        let p = [base, bend, end, target];
        let mut parent = Quat::IDENTITY;
        let mut initial = Quat::IDENTITY;
        std::array::from_fn(|i| {
            initial *= pose[i];
            let axis = (p[i + 1] - p[i]).normalize_or(Vec3::Y);
            let global = (align_axis(initial * Vec3::Y, axis) * initial).normalize();
            let rotation = parent.inverse() * global;
            parent = global;
            rotation
        })
    }
}

#[derive(Component)]
pub(in crate::production_voxel_renderer) struct HandPlayer {
    digits: [Finger; 5],
    action: usize,
    time: f32,
    grip: f32,
    pinch_from: f32,
    pinch: f32,
    pivot: Vec3,
    wire: Option<(Entity, Handle<Mesh>)>,
}

impl HandPlayer {
    /// A close camera can make the ball wider than the entire hand. Rest the
    /// pads on a chord of the upper hemisphere without scaling the wrist.
    pub(super) fn ball_lift(&self, radius: f32) -> Vec3 {
        if radius <= CARRY_RADIUS {
            return Vec3::ZERO;
        }
        let across = (self.digits[0].joints[3] - self.digits[THUMB].joints[3]).normalize_or(Vec3::Y);
        let up = Vec3::NEG_Z.reject_from_normalized(across).normalize_or(Vec3::X);
        up * (radius * radius - CARRY_RADIUS * CARRY_RADIUS).sqrt() * self.pinch
    }

    pub(super) fn pads_from_anchor(&self) -> [Vec3; 5] {
        std::array::from_fn(|i| self.digits[i].joints[3] - self.pivot)
    }

    pub(in crate::production_voxel_renderer) fn anchor(&self, pose: &Transform) -> Vec3 {
        pose.transform_point(self.pivot)
    }

    pub(super) fn bind(source: &gltf::Gltf, mut entity: impl FnMut(&str) -> Option<Entity>) -> Option<Self> {
        let bytes = source.blob.as_deref()?;
        let measurements: serde_json::Value =
            serde_json::from_str(include_str!("../../../assets/hand/hand-specification.json")).ok()?;
        let mut digits = Vec::with_capacity(DIGITS.len());
        for name in DIGITS {
            let mut bones = [Entity::PLACEHOLDER; 3];
            let mut offsets = [Vec3::ZERO; 3];
            let mut poses = [[Quat::IDENTITY; 3]; 5];
            for joint in 0..3 {
                let label = format!("{name}_{joint}");
                bones[joint] = entity(&label)?;
                let node = source.nodes().find(|n| n.name() == Some(&label))?;
                offsets[joint] = Vec3::from(node.transform().decomposed().0);
                for (index, key) in POSES.iter().enumerate() {
                    let clip = source.animations().find(|a| a.name() == Some(*key))?;
                    let channel = clip.channels().find(|c| {
                        c.target().node().index() == node.index()
                            && c.target().property() == gltf::animation::Property::Rotation
                    })?;
                    let ReadOutputs::Rotations(rotations) = channel.reader(|_| Some(bytes)).read_outputs()? else {
                        return None;
                    };
                    poses[index][joint] = Quat::from_array(rotations.into_f32().next()?).normalize();
                }
            }
            let [base, proximal, middle] = offsets;
            // glTF's final bone has no child node. Its remaining segment is
            // measured by the Blender exporter, not inferred from a mesh AABB.
            let key = if name == "Thumb" { "Thumb_MCP_to_tip" } else { name };
            let total = measurements["fingers_m"][key].as_f64()? as f32;
            let distal = total - middle.y - if name == "Thumb" { 0. } else { proximal.y };
            if distal <= 0. {
                return None;
            }
            let mut finger = Finger {
                bones,
                base,
                lengths: [proximal.y, middle.y, distal],
                poses,
                local: poses[0],
                from: poses[0],
                joints: [Vec3::ZERO; 4],
            };
            finger.joints = finger.forward(finger.local);
            digits.push(finger);
        }
        Some(Self {
            digits: digits.try_into().ok()?,
            action: 0,
            time: 1.,
            grip: 0.,
            pinch_from: 0.,
            pinch: 0.,
            pivot: POSE_CONTACTS[0],
            wire: None,
        })
    }

    pub(super) fn drive(&mut self, action: usize, radius: f32, dt: f32, seconds: f32, wrist: &Wrist) -> Vec3 {
        if action != self.action {
            self.action = action;
            self.pinch_from = self.pinch;
            self.time = 0.;
            for digit in &mut self.digits {
                digit.from = digit.local;
            }
        }
        let closing = matches!(action, 2 | 3);
        self.time += dt;
        let phase = (self.time / blend_seconds(action)).clamp(0., 1.);
        let ease = |x: f32| {
            let u = x.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        // Hovering an object sets a pick radius. Only something actually
        // being carried should keep the fingertips apart.
        let span = if action == 3 { radius.clamp(0., CARRY_RADIUS) } else { 0. };
        self.grip += (span - self.grip) * (1. - (-22. * dt).exp());
        let open = if action == 3 { self.grip / CARRY_RADIUS } else { 0. };
        self.pinch = self.pinch_from + (f32::from(closing) - self.pinch_from) * ease(phase);
        for (i, finger) in self.digits.iter_mut().enumerate() {
            let mut goal = if closing {
                std::array::from_fn(|j| finger.poses[2][j].slerp(finger.poses[3][j], open))
            } else {
                finger.poses[action]
            };
            let opposed = i == 0 || i == THUMB;
            if opposed && closing {
                if open > 0. && open < 1. {
                    // The two rounded pads touch slightly beyond their bone
                    // ends. Thin objects nest deeper between the pads.
                    let pad = |p| finger.forward(finger.poses[p])[3] - POSE_CONTACTS[p];
                    let (closed, wide) = (pad(2), pad(3));
                    let axis = closed.normalize().lerp(wide.normalize(), open).normalize();
                    let inset = 0.011 * (open * 8.).min(1.) * (1. - open);
                    let half = closed.length() + (wide.length() - closed.length()) * open - inset;
                    let target = POSE_CONTACTS[2].lerp(POSE_CONTACTS[3], open) + axis * half;
                    goal = finger.reach(goal, target);
                }
            } else if i != 0 {
                // Light stagger through the knuckles. Free fingers trail the
                // wrist in motion and make room for the held object's girth.
                let wave = if seconds > 0. { (seconds * 2.8 + i as f32 * 0.71).sin() } else { 0. };
                let bend = if closing { 0.017 * wave } else { 0.042 * wave + 0.088 * wrist.swing.y };
                for (q, amount) in goal.iter_mut().zip([0.58, 0.87, 0.45]) {
                    *q *= Quat::from_rotation_x(bend * amount);
                }
                goal[0] *= Quat::from_rotation_z(wrist.swing.x * 0.035);
            }
            let delay = if opposed { 0. } else { i as f32 * 0.064 };
            for (j, q) in goal.into_iter().enumerate() {
                let lag = delay + 0.055 * j as f32;
                let k = ease((phase - lag) / (1. - lag));
                finger.local[j] = finger.from[j].slerp(q, k).normalize();
            }
            finger.joints = finger.forward(finger.local);
        }
        let index = self.digits[0].joints[3];
        let thumb = self.digits[THUMB].joints[3];
        self.pivot = index.lerp(thumb, self.pinch * 0.5);
        self.pivot
    }

    pub(super) fn apply(
        &self,
        query: &mut Query<&mut Transform, (Without<GodHand>, Without<Fvr03ProductionVoxelCamera>)>,
    ) {
        for digit in &self.digits {
            for (e, q) in digit.bones.into_iter().zip(digit.local) {
                if let Ok(mut bone) = query.get_mut(e) {
                    bone.rotation = q;
                }
            }
        }
    }
}

