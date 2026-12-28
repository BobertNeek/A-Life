//! Live skeletal control of the Shaper's fingers. Read the local rotations
//! of the five authored rest poses once. The armature, contact and animated
//! wireframe all use the same fixed-length chains, in hand-local 3D space.
use super::*;
use bevy::gltf::gltf::{self, animation::util::ReadOutputs};

#[cfg(all(test, feature = "production-voxel-frontend"))]
mod review;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_grip_corrections_survive_near_parallel_bones() {
        for angle in [0., -0.0002, 0.00035, 0.0006, 0.001, 0.1, std::f32::consts::PI] {
            let axis = Quat::from_rotation_z(angle) * Vec3::Y;
            let corrected = align_axis(Vec3::Y, axis) * Vec3::Y;
            assert!(corrected.distance(axis) < 1e-6, "{angle} {corrected:?} vs {axis:?}");
        }
    }

    fn bind() -> HandPlayer {
        let glb = gltf::Gltf::from_slice(include_bytes!("../../../assets/hand/wizard-god-hand.glb")).unwrap();
        HandPlayer::bind(&glb, |_| Some(Entity::PLACEHOLDER)).expect("Shaper's exported armature")
    }

    #[test]
    fn all_authored_poses_solve_to_the_measured_pointer_and_grip() {
        check_poses(bind());
    }

    fn check_poses(mut hand: HandPlayer) {
        for (state, contact) in POSE_CONTACTS.iter().enumerate() {
            let anchor = hand.drive(state, CARRY_RADIUS, 1., 0., &Wrist::default());
            assert!(anchor.distance(*contact) < 0.0001, "pose {state} finger {anchor:?}, measured {contact:?}");
        }
    }

    #[test]
    fn pinch_meets_at_the_pads_and_carry_opens_along_the_same_axis() {
        check_pinch(bind());
    }

    fn check_pinch(mut hand: HandPlayer) {
        let mut last_span = 0.;
        // Starting on an object must not turn an empty pinch into a grasp.
        hand.drive(1, 0.4, 1., 0., &Wrist::default());
        for step in 0..=30 {
            let r = step as f32 * 0.01;
            let (action, radius) = if step == 0 { (2, 0.4) } else { (3, r) };
            let pivot = hand.drive(action, radius, 1., 0., &Wrist::default());
            let index = hand.digits[0].joints;
            let thumb = hand.digits[THUMB].joints;
            let contact = index[3] - thumb[3];
            let axis = contact.normalize();
            let span = contact.length();
            assert!(axis.dot(Vec3::Y) > 0.96, "tips separated sideways at {r}");
            assert!(span > last_span && (span - 2. * r).abs() < 0.038, "span {span} at {r}");
            assert!(pivot.distance((index[3] + thumb[3]) * 0.5) < 1e-5);
            // Both distal bones must point into the grip, and leave the
            // open arch behind the contact instead of folding into a fist.
            assert!((index[2] - index[3]).normalize().dot(axis) > 0.57);
            assert!((thumb[3] - thumb[2]).normalize().dot(axis) > 0.57);
            assert!(index[1].z + 0.4 < pivot.z && index[1].y > pivot.y + 0.24);
            last_span = span;
        }
        let across = (hand.digits[0].joints[3] - hand.digits[THUMB].joints[3]).normalize();
        for radius in [0.30, 0.42, 0.8, 2.7] {
            for sign in [-1., 1.] {
                let pad = hand.ball_lift(radius) + sign * CARRY_RADIUS * across;
                assert!((pad.length() - radius).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn tilted_hands_clear_a_slope_with_each_pad_and_the_cuff() {
        check_slope(bind(), |_, _, _, _, _| {});
    }

    fn check_slope(mut hand: HandPlayer, mut sample: impl FnMut(&HandPlayer, usize, f32, f32, [f32; 4])) {
        let ground = Vec3::new(3.2, 7., -2.7);
        let grade = Vec3::new(0.65, 0., -0.25);
        for state in [0, 1, 4] {
            hand.drive(state, 0., 1., 1.31, &Wrist::default());
            for pitch in [0., 21., 47., 76., 90.] {
                for yaw in [0., 1.3, 2.9, 4.6] {
                    let camera = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-f32::to_radians(pitch));
                    let mut pose = pose_transform(camera, ground, 30., state);
                    let slope = |p: Vec3| ground.y + (p - ground).dot(grade);
                    clear_ground(&mut pose, state, ground, Some(&hand), |p| Some(slope(p)));
                    let contact = pose.transform_point(POSE_CONTACTS[state]);
                    assert!(ground.xz().distance(contact.xz()) < 1e-4);
                    for p in
                        hand.pads_from_anchor().map(|pad| POSE_CONTACTS[state] + pad).into_iter().chain([Vec3::ZERO])
                    {
                        let point = pose.transform_point(p);
                        assert!(point.y > slope(point) + 0.06, "pitch {pitch} yaw {yaw} state {state}");
                    }
                    // The dot product with a skinned point in hand space gives
                    // its vertical clearance above this plane in world metres.
                    let normal = Vec3::Y - grade;
                    let plane = pose.to_matrix().transpose() * normal.extend(-normal.dot(ground));
                    sample(&hand, state, pitch, yaw, plane.to_array());
                }
            }
        }
    }

    #[test]
    fn live_grip_adapts_to_radius_without_stretching_or_skipping_a_joint() {
        check_reach(bind());
    }

    fn check_reach(mut hand: HandPlayer) {
        let mut old = hand.digits[THUMB].joints[3];
        let mut widths = vec![];
        for (action, radius) in [(1, 0.), (2, 0.), (3, 0.1), (3, 1.), (4, 0.)] {
            for n in 1..=40 {
                hand.drive(action, radius, 1. / 60., n as f32 / 60., &Wrist::default());
                for f in hand.digits {
                    for j in 0..3 {
                        assert!((f.joints[j + 1].distance(f.joints[j]) - f.lengths[j]).abs() < 1e-5);
                    }
                }
                let tip = hand.digits[THUMB].joints[3];
                assert!(tip.distance(old) < 0.16, "sudden thumb movement in pose {action}");
                old = tip;
            }
            if action == 3 {
                let index = hand.digits[0].joints[3];
                let thumb = hand.digits[THUMB].joints[3];
                assert!(hand.pivot.distance((index + thumb) * 0.5) < 0.0001);
                widths.push(thumb.distance(index));
            }
        }
        assert!(widths[1] > widths[0] + 0.24, "{widths:?}");
    }

    fn solved_joints(player: &HandPlayer) -> serde_json::Map<String, serde_json::Value> {
        let mut joints = serde_json::Map::new();
        for (digit, name) in player.digits.iter().zip(DIGITS) {
            let mut rotation = Quat::IDENTITY;
            for (i, local) in digit.local.iter().enumerate() {
                rotation *= *local;
                let world = Mat4::from_rotation_translation(rotation, digit.joints[i]);
                joints.insert(format!("{name}_{i}"), serde_json::json!(world.to_cols_array()));
            }
        }
        joints
    }

    #[test]
    #[ignore = "Use QUALIA_HAND_REVIEW_ROOT to check a separate hand against the production solver."]
    fn ferracotta_candidate_matches_the_authored_hand_contract() {
        let root = std::env::var_os("QUALIA_HAND_REVIEW_ROOT").expect("directory containing hand/wizard-god-hand.glb");
        let bytes = std::fs::read(std::path::PathBuf::from(root).join(PATH)).unwrap();
        let glb = gltf::Gltf::from_slice(&bytes).unwrap();
        let candidate =
            || HandPlayer::bind(&glb, |_| Some(Entity::PLACEHOLDER)).expect("five named fingers and five poses");
        check_poses(candidate());
        check_pinch(candidate());
        let capture = std::env::var_os("QUALIA_HAND_CONTACTS");
        let mut slopes = [Vec::new(), Vec::new()];
        for (hand, cases) in [bind(), candidate()].into_iter().zip(&mut slopes) {
            check_slope(hand, |player, state, pitch, yaw, plane| {
                if capture.is_some() {
                    cases.push(serde_json::json!({
                        "action": POSES[state], "pitch_degrees": pitch, "yaw_radians": yaw,
                        "plane": plane, "joints": solved_joints(player)
                    }));
                }
            });
        }
        check_reach(candidate());
        // Catch a different joint frame even when two errors cancel out
        // at the tip. The two rigs must follow the same motion between keys.
        let (mut a, mut b) = (bind(), candidate());
        let mut motion = [Vec::new(), Vec::new()];
        let mut largest = 0_f32;
        for (action, radius) in [(0, 0.), (1, 0.), (2, 0.), (3, 0.05), (3, 0.15), (3, 0.30), (4, 0.)] {
            for frame in 0..36 {
                let time = frame as f32 / 60.;
                let wrist = Wrist::default();
                a.drive(action, radius, 1. / 60., time, &wrist);
                b.drive(action, radius, 1. / 60., time, &wrist);
                if capture.is_some() {
                    for (player, frames) in [&a, &b].into_iter().zip(&mut motion) {
                        frames.push(serde_json::json!({
                            "action": POSES[action], "frame": frame, "radius": radius, "joints": solved_joints(player)
                        }));
                    }
                }
                for (left, right) in a.digits.iter().zip(&b.digits) {
                    for (p, q) in left.joints.iter().zip(&right.joints) {
                        largest = largest.max(p.distance(*q));
                    }
                }
            }
        }
        println!("Maximum difference across the 252 hand frames was {largest:.8} m");
        assert!(largest < 0.0001, "fingers deviate by {largest} m");
        // Capture the actual solved joint transforms for checking the skin against
        // sphere surfaces. The zero-width grasp and the wide carry share a rig.
        if let Some(path) = capture {
            let samples = [("live", bind(), 0), ("candidate", candidate(), 1)].map(|(label, mut player, id)| {
                let poses: Vec<_> = (0..=30)
                    .map(|i| i as f32 * 0.01)
                    // Check intermediate sizes as well as the regular contact samples.
                    .chain((1..30).map(|i| i as f32 * 0.01 + 0.005))
                    .chain([0.42, 0.8, 2.7])
                    .map(|radius| {
                        let action = if radius == 0. { 2 } else { 3 };
                        let pivot = player.drive(action, radius, 1., 0., &Wrist::default());
                        let center = pivot - player.ball_lift(radius);
                        serde_json::json!({"radius":radius, "center":center.to_array(), "joints":solved_joints(&player)})
                    })
                    .collect();
                serde_json::json!({"hand":label, "poses":poses, "slopes":slopes[id], "motion":motion[id]})
            });
            let file = std::fs::File::create_new(path).expect("unused contact capture path");
            serde_json::to_writer(file, &samples).unwrap();
        }
    }
}
