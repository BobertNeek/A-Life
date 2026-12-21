//! A pose is authored in the same local coordinates that the solver emits.
//! Direction and length are independent of girth, and of a limb's socket.
use super::*;
use crate::blueprint::{ModularAttachment, MAX_SCALE, MIN_SCALE};
use crate::math::{all_finite, quat_from_euler_xyz, quat_rotate};

impl ModularAttachment {
    /// Move one joint in creature space relative to its location at the start
    /// of an edit. Adjacent shafts stretch, all other joints stay put.
    /// Pass the same starting part and pose on every pointer update.
    pub fn with_joint_offset(
        &self,
        pose: &SolvedLimbPose,
        index: usize,
        delta: [f32; 3],
    ) -> Result<Self, &'static str> {
        let mut part = self.clone();
        let chain = part.limb_chain.as_mut().ok_or("Select a limb")?;
        if pose.attachment_id != self.id
            || pose.joints.len() != chain.segments.len() + 1
            || index == 0
            || index >= pose.joints.len()
            || !all_finite(delta)
            || !pose.joints.iter().all(|&p| all_finite(p))
        {
            return Err("Choose a joint between the socket and the tip");
        }
        if delta == [0.; 3] {
            return Ok(part);
        }
        let mut joints = pose.joints.clone();
        joints[index] = add(joints[index], delta);
        let old_scale = self.scale.iter().sum::<f32>() / 3.;
        if !all_finite(self.scale) || !old_scale.is_finite() || old_scale <= 0.0 {
            return Err("Invalid limb scale");
        }
        let mut next_scale = old_scale.max(MIN_SCALE);
        let mut maximum = MAX_SCALE;
        let mut lengths = Vec::with_capacity(chain.segments.len());
        let [x, y, z, w] = quat_from_euler_xyz(self.rotation_xyz);
        let directions = &mut part.design.joint_directions;
        directions.clear();
        for (i, pair) in joints.windows(2).enumerate() {
            let step = sub(pair[1], pair[0]);
            let d = len(step);
            if !d.is_finite() || d < 0.03 - 1.0e-5 {
                return Err("Leave a little space between joints");
            }
            let dir = if pose.mirrored { mirror_x(step) } else { step };
            directions.push(normalize_or(quat_rotate([-x, -y, -z, w], dir), [0., -1., 0.]));
            let seg = &chain.segments[i];
            let length = if i == index || i + 1 == index { d } else { seg.length * old_scale };
            lengths.push(length);
            next_scale = next_scale.max(length / 1.5);
            maximum = maximum.min(length / 0.05);
        }

        // Very long thin limbs can already be at the per-segment limit even
        // though the visible limb is short. Rebalance scale and radii together.
        let largest = self.scale.into_iter().fold(0., f32::max);
        maximum = maximum.min(old_scale * MAX_SCALE / largest);
        if next_scale > maximum + 1.0e-5 {
            return Err("Keep the joint within reach");
        }
        let ratio = next_scale.min(maximum) / old_scale;
        if ratio > 1.00001 {
            part.scale = self.scale.map(|v| (v * ratio).clamp(MIN_SCALE, MAX_SCALE));
            if let AttachmentAnchor::SdfSurface { embed_depth, .. } = &mut part.anchor {
                *embed_depth *= self.scale[2].clamp(0.25, 2.5) / part.scale[2].clamp(0.25, 2.5);
            }
        }
        let mean = part.scale.iter().sum::<f32>() / 3.;
        let mut reach = [0.; 3];
        for (i, (seg, length)) in chain.segments.iter_mut().zip(lengths).enumerate() {
            if i == index || i + 1 == index || old_scale != mean {
                seg.length = (length / mean).clamp(0.05, 1.5);
            }
            if old_scale != mean {
                seg.start_radius = (seg.start_radius * old_scale / mean).clamp(0.015, 0.4);
                seg.end_radius = (seg.end_radius * old_scale / mean).clamp(0.012, 0.4);
            }
            reach = add(reach, scale(directions[i], seg.length));
        }
        if directions.len() > 1 {
            let axis = normalize_or(reach, [0., -1., 0.]);
            let bend = sub(directions[0], scale(axis, dot(directions[0], axis)));
            chain.pole_dir = normalize_or(bend, chain.pole_dir);
        }
        Ok(part)
    }

    /// Swing the bend around the socket-to-tip axis without moving the tip.
    pub fn turn_bend(&mut self, angle: f32) {
        let Some(chain) = &mut self.limb_chain else { return };
        let dirs = &mut self.design.joint_directions;
        let axis = dirs.iter().zip(&chain.segments).fold([0.; 3], |v, (&dir, s)| add(v, scale(dir, s.length)));
        let (s, c) = (angle * 0.5).sin_cos();
        let [x, y, z] = scale(normalize_or(axis, [0., 1., 0.]), s);
        for v in dirs.iter_mut().chain(std::iter::once(&mut chain.pole_dir)) {
            *v = normalize_or(quat_rotate([x, y, z, c], *v), *v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve(bp: &CreatureBlueprint, id: u32, mirror: bool) -> SolvedLimbPose {
        solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., 0.)
            .limbs
            .into_iter()
            .find(|l| l.attachment_id == id && l.mirrored == mirror)
            .unwrap()
    }

    #[test]
    fn edit_either_side_of_a_rotated_scaled_limb_and_reopen() {
        for role in [PartRole::ManipulatorLimb, PartRole::LocomotionLimb] {
            for mirrored in [true, false] {
                let mut bp = CreatureBlueprint::preset_biped();
                let i = bp.attachments.iter().position(|p| p.role == role).unwrap();
                let id = bp.attachments[i].id;
                bp.attachments[i].scale = [0.8, 1.1, 1.25];
                bp.attachments[i].rotation_xyz = [0.4, -0.23, 0.8];
                for idx in [2, 1] {
                    let start = solve(&bp, id, mirrored);
                    let delta = [0.072, -0.032, 0.11];
                    bp.attachments[i] = bp.attachments[i].with_joint_offset(&start, idx, delta).unwrap();
                    bp.validate().unwrap();
                    bp = serde_json::from_slice(&serde_json::to_vec(&bp).unwrap()).unwrap();
                    let after = solve(&bp, id, mirrored);
                    let other = solve(&bp, id, !mirrored);
                    for (j, &p) in start.joints.iter().enumerate() {
                        let expected = if j == idx { add(p, delta) } else { p };
                        assert!(distance(after.joints[j], expected) < 0.00001);
                        assert!(
                            distance(
                                sub(after.joints[j], after.joints[0]),
                                mirror_x(sub(other.joints[j], other.joints[0]))
                            ) < 0.00001
                        );
                    }
                }
                let tip = *solve(&bp, id, false).joints.last().unwrap();
                bp.attachments[i].turn_bend(1.5);
                assert!(distance(*solve(&bp, id, false).joints.last().unwrap(), tip) < 0.00001);
                let other = crate::topology::unpair(&mut bp, id, true).unwrap();
                bp.validate().unwrap();
                assert!(distance(*solve(&bp, other, false).joints.last().unwrap(), mirror_x(tip)) < 0.04);
            }
        }
    }

    #[test]
    fn a_max_length_thin_leg_still_allows_moving_the_hoof() {
        let mut bp = CreatureBlueprint::preset_biped();
        let i = bp.attachments.iter().position(|a| a.role == PartRole::LocomotionLimb).unwrap();
        let id = bp.attachments[i].id;
        bp.attachments[i].scale = [0.36; 3];
        for s in &mut bp.attachments[i].limb_chain.as_mut().unwrap().segments {
            s.length = 1.5;
        }
        let radius = |a: &ModularAttachment| a.limb_chain.as_ref().unwrap().segments[1].end_radius * a.scale[0];
        let r = radius(&bp.attachments[i]);
        let before = solve(&bp, id, false);
        let delta = [0.04, -0.175, 0.];
        bp.attachments[i] = bp.attachments[i].with_joint_offset(&before, 2, delta).unwrap();
        bp.validate().unwrap();
        let after = solve(&bp, id, false);
        assert!(distance(after.joints[2], add(before.joints[2], delta)) < 0.00001);
        assert!(distance(after.joints[1], before.joints[1]) < 0.00001);
        assert!((radius(&bp.attachments[i]) - r).abs() < 0.00001);
    }
}
