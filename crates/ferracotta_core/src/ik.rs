//! Engine-agnostic procedural animation & inverse kinematics solver (2-bone analytic + FABRIK).
//!
//! Animates arbitrary creature morphologies (0-leg slither, biped, quadruped, hexapod,
//! multi-armed, long-tailed) deterministically from an `AnimationActivity` state and time phase.

use std::f32::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::blueprint::{AttachmentAnchor, CreatureBlueprint, LimbChain, PartRole, SymmetryMode};
use crate::math::{add, cross, distance, dot, len, lerp, lerp3, mirror_x, normalize_or, scale, sub};
use crate::sdf::SpineSdf;

/// High-level activity supplied by the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AnimationActivity {
    #[default]
    Idle,
    Moving,
    Inspecting,
    Interacting,
    Resting,
    Sleeping,
    Signaling,
    Hurt,
    Afraid,
    Curious,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SolvedLimbPose {
    pub attachment_id: u32,
    pub mirrored: bool,
    pub role: PartRole,
    /// Solved joint positions in creature-local coordinates (`len == segments.len() + 1`).
    pub joints: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SolvedCreaturePose {
    /// Root vertical offset so the lowest foot/belly rests cleanly on `ground_y`.
    pub root_y_offset: f32,
    /// Root pitch/yaw/roll (radians).
    pub root_rotation_xyz: [f32; 3],
    /// Displaced spine node positions in creature-local space.
    pub spine_positions: Vec<[f32; 3]>,
    /// Solved joint chains for every limb/tail attachment instance.
    pub limbs: Vec<SolvedLimbPose>,
}

/// Analytic 2-bone inverse kinematics solver using the law of cosines.
///
/// Returns `[root, mid_joint, end_effector]` guaranteed to be finite and respect bone lengths.
pub fn solve_two_bone_ik(root: [f32; 3], target: [f32; 3], len1: f32, len2: f32, pole_dir: [f32; 3]) -> [[f32; 3]; 3] {
    let l1 = len1.max(1.0e-3);
    let l2 = len2.max(1.0e-3);
    let to_target = sub(target, root);
    let raw_dist = len(to_target);
    let dir = normalize_or(to_target, [0.0, -1.0, 0.0]);

    let min_reach = (l1 - l2).abs() + 1.0e-3;
    let max_reach = (l1 + l2) - 1.0e-3;
    let d = raw_dist.clamp(min_reach, max_reach);

    // Law of cosines for angle at root between `dir` and upper bone.
    let cos_angle = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_angle = (1.0 - cos_angle * cos_angle).max(0.0).sqrt();

    // Project pole direction perpendicular to root->target axis.
    let pole_unit = normalize_or(pole_dir, [0.0, 0.0, -1.0]);
    let proj = sub(pole_unit, scale(dir, dot(pole_unit, dir)));
    let bend_axis = if len(proj) > 1.0e-5 {
        normalize_or(proj, [0.0, 0.0, -1.0])
    } else {
        let fallback = if dir[0].abs() < 0.9 { cross(dir, [1.0, 0.0, 0.0]) } else { cross(dir, [0.0, 0.0, 1.0]) };
        normalize_or(fallback, [0.0, 0.0, -1.0])
    };

    let mid = add(root, add(scale(dir, l1 * cos_angle), scale(bend_axis, l1 * sin_angle)));
    let end = add(root, scale(dir, d));
    [root, mid, end]
}

/// General N-segment FABRIK inverse kinematics solver with optional pole guidance.
pub fn solve_fabrik(
    root: [f32; 3],
    segment_lengths: &[f32],
    target: [f32; 3],
    pole_dir: [f32; 3],
    iterations: u8,
) -> Vec<[f32; 3]> {
    if segment_lengths.is_empty() {
        return vec![root];
    }
    if segment_lengths.len() == 2 {
        return solve_two_bone_ik(root, target, segment_lengths[0], segment_lengths[1], pole_dir).to_vec();
    }

    let total_len: f32 = segment_lengths.iter().copied().sum();
    let to_target = sub(target, root);
    let dist = len(to_target);
    let dir = normalize_or(to_target, [0.0, -1.0, 0.0]);
    let pole = normalize_or(pole_dir, [0.0, 0.0, -1.0]);

    // Initialize chain slightly biased toward pole_dir so colinear targets still bend smoothly.
    let mut joints = Vec::with_capacity(segment_lengths.len() + 1);
    joints.push(root);
    let mut cur = root;
    for (i, &seg_len) in segment_lengths.iter().enumerate() {
        let bend = if i < segment_lengths.len() / 2 { 0.12 } else { -0.12 };
        let step_dir = normalize_or(add(dir, scale(pole, bend)), dir);
        cur = add(cur, scale(step_dir, seg_len.max(1.0e-3)));
        joints.push(cur);
    }

    if dist >= total_len - 1.0e-4 {
        let mut p = root;
        joints[0] = root;
        for (i, &seg_len) in segment_lengths.iter().enumerate() {
            p = add(p, scale(dir, seg_len.max(1.0e-3)));
            joints[i + 1] = p;
        }
        return joints;
    }

    let n = joints.len();
    for _ in 0..iterations.max(1) {
        // Backward pass from target to root.
        joints[n - 1] = target;
        for i in (0..n - 1).rev() {
            let seg_len = segment_lengths[i].max(1.0e-3);
            let d = normalize_or(sub(joints[i], joints[i + 1]), [0.0, 1.0, 0.0]);
            joints[i] = add(joints[i + 1], scale(d, seg_len));
        }

        // Forward pass pinning root back in place.
        joints[0] = root;
        for i in 0..n - 1 {
            let seg_len = segment_lengths[i].max(1.0e-3);
            let d = normalize_or(sub(joints[i + 1], joints[i]), [0.0, -1.0, 0.0]);
            joints[i + 1] = add(joints[i], scale(d, seg_len));
        }

        if distance(joints[n - 1], target) < 1.0e-3 {
            break;
        }
    }

    joints
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolvedLimbAttachmentPoint {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub mirrored: bool,
}

/// Resolve world/local surface position and outward normal for an `AttachmentAnchor::LimbJoint`
/// given a solved creature pose (automatically follows live IK animation and mirrors cleanly
/// when the parent limb is bilateral!).
pub fn resolve_limb_joint_points(
    blueprint: &CreatureBlueprint,
    pose: &SolvedCreaturePose,
    anchor: &AttachmentAnchor,
    child_symmetry: SymmetryMode,
) -> Vec<SolvedLimbAttachmentPoint> {
    let AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, t, radial_dir, parent_mirrored } = anchor
    else {
        return Vec::new();
    };
    let Some(parent) = blueprint.attachments.iter().find(|a| a.id == *parent_attachment_id) else {
        return Vec::new();
    };
    let Some(chain) = &parent.limb_chain else {
        return Vec::new();
    };
    let seg_idx = usize::from(*segment_index).min(chain.segments.len().saturating_sub(1));
    let seg = chain.segments[seg_idx];
    let mean_scale = ((parent.scale[0] + parent.scale[1] + parent.scale[2]) / 3.0).max(0.1);
    let radius = lerp(seg.start_radius, seg.end_radius, t.clamp(0.0, 1.0)) * mean_scale;

    let matching_limbs: Vec<&SolvedLimbPose> =
        pose.limbs.iter().filter(|l| l.attachment_id == *parent_attachment_id).collect();
    let parent_is_paired = matching_limbs.len() >= 2;

    let mut out = Vec::new();
    for solved in matching_limbs {
        if child_symmetry == SymmetryMode::Single && parent_is_paired && solved.mirrored != *parent_mirrored {
            continue;
        }
        if seg_idx + 1 >= solved.joints.len() {
            continue;
        }
        let a = solved.joints[seg_idx];
        let b = solved.joints[seg_idx + 1];
        let center = lerp3(a, b, t.clamp(0.0, 1.0));
        let bone_axis = normalize_or(sub(b, a), [0.0, -1.0, 0.0]);

        let push_point = |dir_in: [f32; 3], is_mirrored: bool, dst: &mut Vec<SolvedLimbAttachmentPoint>| {
            let perp = sub(dir_in, scale(bone_axis, dot(dir_in, bone_axis)));
            let normal = normalize_or(perp, dir_in);
            let pos = add(center, scale(normal, radius * 0.86));
            dst.push(SolvedLimbAttachmentPoint { position: pos, normal, mirrored: is_mirrored });
        };

        let base_dir = normalize_or(*radial_dir, [1.0, 0.0, 0.0]);
        if !parent_is_paired && child_symmetry == SymmetryMode::BilateralX {
            // Bilateral child mounted on a single centerline limb (e.g., tail): emit both left & right!
            push_point(base_dir, false, &mut out);
            push_point(mirror_x(base_dir), true, &mut out);
        } else {
            let dir = if solved.mirrored { mirror_x(base_dir) } else { base_dir };
            push_point(dir, solved.mirrored, &mut out);
        }
    }
    out
}

/// Solve a full procedural creature pose for a given activity, animation phase (seconds),
/// normalized locomotion speed `[0..1]`, and local ground plane height `ground_y`.
pub fn solve_creature_pose(
    blueprint: &CreatureBlueprint,
    activity: AnimationActivity,
    time_sec: f32,
    speed: f32,
    ground_y: f32,
) -> SolvedCreaturePose {
    // Use spine-only SDF for root resolution so limb roots stay anchored cleanly inside the collars.
    let sdf = SpineSdf::from_blueprint_spine_only(blueprint);
    let nodes = sdf.nodes();
    let t = if time_sec.is_finite() { time_sec } else { 0.0 };
    let spd = if speed.is_finite() { speed.clamp(0.0, 1.5) } else { 0.0 };

    let leg_attachment_count: usize =
        blueprint.attachments.iter().filter(|a| a.role == PartRole::LocomotionLimb).map(|a| a.instance_count()).sum();
    let is_legless = leg_attachment_count == 0;

    // 1. Spine procedural wave (breathing, walk bob, or serpent slither).
    let (breath_amp, walk_freq, slither_amp) = match activity {
        AnimationActivity::Moving => (0.014, 4.8 + spd * 2.4, if is_legless { 0.14 } else { 0.025 }),
        AnimationActivity::Sleeping => (0.010, 1.2, 0.0),
        AnimationActivity::Resting => (0.012, 1.6, 0.0),
        AnimationActivity::Afraid | AnimationActivity::Hurt => (0.018, 9.5, 0.03),
        AnimationActivity::Curious | AnimationActivity::Inspecting => (0.015, 2.8, 0.015),
        AnimationActivity::Interacting | AnimationActivity::Signaling => (0.016, 3.6, 0.015),
        AnimationActivity::Idle => (0.012, 2.1, 0.008),
    };

    let mut spine_positions = Vec::with_capacity(nodes.len());
    let node_denom = nodes.len().saturating_sub(1).max(1) as f32;
    for (i, n) in nodes.iter().enumerate() {
        let u = i as f32 / node_denom;
        let mut p = n.position;
        p[1] += (t * 2.2 + u * 1.4).sin() * breath_amp;
        if activity == AnimationActivity::Moving {
            let phase = t * walk_freq - u * 4.2;
            p[0] += phase.sin() * slither_amp * (0.35 + 0.65 * u);
            if !is_legless {
                p[1] += (t * walk_freq * 2.0).sin().abs() * 0.028 * spd.max(0.5);
            }
        } else if activity == AnimationActivity::Curious || activity == AnimationActivity::Inspecting {
            p[0] += (t * 1.9).sin() * 0.03 * u;
        }
        if activity == AnimationActivity::Idle {
            // Weight travels through the pelvis with a lagging neck.
            p[0] += 0.016 * (t * 1.43 - u * 1.3).sin() * (1. - u * 0.47);
            p[2] -= 0.009 * (t * 2.2).sin() * (u * std::f32::consts::PI).sin();
        }
        spine_positions.push(p);
    }

    let root_rotation_xyz = match activity {
        AnimationActivity::Sleeping => [0.06, 0.0, 1.15],
        AnimationActivity::Resting => [-0.14, (t * 1.1).sin() * 0.03, 0.0],
        AnimationActivity::Afraid => [0.08, (t * 11.0).sin() * 0.08, (t * 11.0).cos() * 0.04],
        AnimationActivity::Hurt => [0.10, 0.0, 0.14],
        AnimationActivity::Curious | AnimationActivity::Inspecting => [-0.05, (t * 1.6).sin() * 0.14, 0.0],
        AnimationActivity::Moving => [0.04 * spd.max(0.4), (t * walk_freq).sin() * 0.05, 0.0],
        AnimationActivity::Interacting | AnimationActivity::Signaling => [0.0, (t * 2.6).sin() * 0.12, 0.0],
        AnimationActivity::Idle => [(t * 1.5).sin() * 0.012, (t * 0.9).sin() * 0.03, 0.0],
    };

    // 2. Solve limb chains (locomotion legs, manipulator arms, and flexible tails).
    let mut limbs = Vec::new();
    let mut leg_ordinal = 0usize;
    // Measure support in the tilted pose. A rolled sleeping animal rests
    // on its side. Imported cages can end well above the visible feet.
    let [x, y, z, w] = crate::math::quat_from_euler_xyz(root_rotation_xyz);
    let up = crate::math::quat_rotate([-x, -y, -z, w], [0., 1., 0.]);
    let mut lowest_point_y = f32::INFINITY;
    if let Some(body) = blueprint.design.source.as_ref().filter(|s| !s.contacts.is_empty() && nodes.len() >= 2) {
        for p in body.contact_points() {
            let (bind, _, index, t) = body.bind_point(p, nodes);
            let delta = |i: usize| sub(spine_positions[i], nodes[i].position);
            let posed = add(bind, lerp3(delta(index), delta(index + 1), t));
            lowest_point_y = lowest_point_y.min(dot(posed, up));
        }
    } else {
        for (p, n) in spine_positions.iter().zip(nodes) {
            let (s, c) = n.roll_rad.sin_cos();
            let local = [up[0] * c - up[2] * s, up[1], up[0] * s + up[2] * c];
            let extent = n.radius * len(crate::math::mul_elem(local, n.stretch));
            lowest_point_y = lowest_point_y.min(dot(*p, up) - extent);
        }
    }

    for att in &blueprint.attachments {
        let Some(chain) = &att.limb_chain else {
            if let Some(source) = att.design.source.as_ref().filter(|s| !s.contacts.is_empty()) {
                use crate::math::{attachment_frame_quat, mul_elem, quat_from_euler_xyz, quat_mul, quat_rotate};
                let (lo, hi) = source
                    .contact_points()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(v[2]), b.max(v[2])));
                for point in sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale) {
                    let mut euler = att.rotation_xyz;
                    if point.mirrored {
                        euler[1] *= -1.;
                        euler[2] *= -1.;
                    }
                    let q = quat_mul(attachment_frame_quat(point.normal), quat_from_euler_xyz(euler));
                    let sample = sdf.sample(point.position);
                    let mut root = point.position;
                    for (i, weight) in sample.joint_indices.into_iter().zip(sample.joint_weights) {
                        let i = i as usize;
                        if let Some(node) = nodes.get(i) {
                            root = add(root, scale(sub(spine_positions[i], node.position), weight));
                        }
                    }
                    for p in source.contact_points() {
                        let mut p = att.design.contact(p, lo, hi);
                        if point.mirrored {
                            p = mirror_x(p);
                        }
                        let world = add(root, quat_rotate(q, mul_elem(p, att.scale)));
                        lowest_point_y = lowest_point_y.min(dot(world, up));
                    }
                }
            }
            continue;
        };
        let resolved = sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale);
        let mean_scale = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
        let seg_lengths: Vec<f32> = chain.segments.iter().map(|s| (s.length * mean_scale).max(0.03)).collect();
        let total_len: f32 = seg_lengths.iter().sum();

        for pt in resolved {
            let sample = sdf.sample(pt.position);
            let mut root = pt.position;
            for (index, weight) in sample.joint_indices.into_iter().zip(sample.joint_weights) {
                let i = index as usize;
                if let Some(node) = nodes.get(i) {
                    root = add(root, scale(sub(spine_positions[i], node.position), weight));
                }
            }
            let mut pole = chain.pole_dir;
            if pt.mirrored {
                pole[0] = -pole[0];
            }

            let mut joints = match att.role {
                PartRole::LocomotionLimb => {
                    // Alternate phase across left/right and front/back pairs (biped/quadruped/hexapod).
                    let pair_idx = leg_ordinal / 2;
                    let side_phase = if pt.mirrored { 0.5 } else { 0.0 };
                    let pair_phase = (pair_idx as f32) * 0.5;
                    let gait_phase = (t * walk_freq / TAU + side_phase + pair_phase).fract() * TAU;
                    leg_ordinal += 1;

                    let stance_y = (root[1] - total_len * 0.86).max(ground_y);
                    let rest_foot = [root[0] + pt.normal[0] * total_len * 0.18, stance_y, root[2]];

                    let target = match activity {
                        AnimationActivity::Moving => {
                            let stride = total_len * 0.34 * spd.max(0.55);
                            let lift = gait_phase.sin().max(0.0) * total_len * 0.22;
                            [rest_foot[0], rest_foot[1] + lift, rest_foot[2] - gait_phase.cos() * stride]
                        }
                        AnimationActivity::Resting | AnimationActivity::Sleeping => {
                            [rest_foot[0], root[1] - total_len * 0.45, rest_foot[2] - total_len * 0.35]
                        }
                        AnimationActivity::Afraid => {
                            [rest_foot[0], rest_foot[1] + (gait_phase * 2.0).sin().abs() * 0.04, rest_foot[2]]
                        }
                        _ => rest_foot,
                    };

                    solve_fabrik(root, &seg_lengths, target, pole, 6)
                }
                PartRole::ManipulatorLimb => {
                    let side_sign =
                        if root[0] < -1.0e-4 || root[0].abs() <= 1.0e-4 && pt.mirrored { -1.0 } else { 1.0 };
                    // Bend the waving elbow out and down, keeping the palm upright.
                    if activity == AnimationActivity::Signaling && !pt.mirrored {
                        pole = [0.8, -0.85, -0.28];
                    }
                    let swing = (t * walk_freq).sin() * if pt.mirrored { -1.0 } else { 1.0 };
                    let target = match activity {
                        AnimationActivity::Signaling if !pt.mirrored => add(
                            root,
                            [
                                side_sign * total_len * (0.60 + 0.105 * (t * 5.0).sin()),
                                total_len * 0.49 + (t * 5.0).cos() * 0.04,
                                -total_len * 0.30,
                            ],
                        ),
                        AnimationActivity::Inspecting => {
                            add(root, [side_sign * total_len * 0.19, -total_len * 0.40, -total_len * 0.595])
                        }
                        AnimationActivity::Interacting => add(
                            root,
                            [side_sign * total_len * 0.12, -total_len * 0.15 + swing * 0.06, -total_len * 0.78],
                        ),
                        AnimationActivity::Moving => {
                            add(root, [side_sign * total_len * 0.22, -total_len * 0.62, -swing * total_len * 0.38])
                        }
                        AnimationActivity::Afraid => {
                            add(root, [side_sign * total_len * 0.16, total_len * 0.12, -total_len * 0.55])
                        }
                        _ => add(
                            root,
                            [
                                side_sign * total_len * (0.26 + 0.022 * (t * 1.87 + side_sign).sin()),
                                -total_len * 0.875,
                                -total_len * 0.18 + (t * 1.8).sin() * 0.03 * side_sign,
                            ],
                        ),
                    };
                    solve_fabrik(root, &seg_lengths, target, pole, 6)
                }
                PartRole::Tail => solve_tail_chain(root, pt.normal, chain, mean_scale, activity, t, &att.part_id),
                _ => {
                    let tip = add(root, scale(normalize_or(pt.normal, [0.0, 0.0, 1.0]), total_len * 0.85));
                    solve_fabrik(root, &seg_lengths, tip, pole, 4)
                }
            };

            if att.rotation_xyz != [0.; 3] {
                let mut euler = att.rotation_xyz;
                if pt.mirrored {
                    euler[1] *= -1.;
                    euler[2] *= -1.;
                }
                let q = crate::math::quat_from_euler_xyz(euler);
                for p in joints.iter_mut().skip(1) {
                    *p = add(root, crate::math::quat_rotate(q, sub(*p, root)));
                }
            }
            if att.role == PartRole::LocomotionLimb {
                if let Some(&tip) = joints.last() {
                    let tip_r = chain.segments.last().map_or(0.03, |s| s.end_radius * mean_scale);
                    lowest_point_y = lowest_point_y.min(dot(tip, up) - tip_r);
                }
            }

            limbs.push(SolvedLimbPose { attachment_id: att.id, mirrored: pt.mirrored, role: att.role, joints });
        }
    }

    let root_y_offset = if lowest_point_y.is_finite() { ground_y - lowest_point_y } else { 0.0 };

    SolvedCreaturePose { root_y_offset, root_rotation_xyz, spine_positions, limbs }
}

fn solve_tail_chain(
    root: [f32; 3],
    normal: [f32; 3],
    chain: &LimbChain,
    scale_factor: f32,
    activity: AnimationActivity,
    time_sec: f32,
    style: &str,
) -> Vec<[f32; 3]> {
    let base_dir = normalize_or([normal[0] * 0.3, normal[1] * 0.4 + 0.12, normal[2].max(0.45)], [0.0, 0.15, 1.0]);
    let (wag_amp, wag_freq) = match activity {
        AnimationActivity::Moving => (0.28, 5.2),
        AnimationActivity::Signaling | AnimationActivity::Curious => (0.34, 4.4),
        AnimationActivity::Sleeping => (0.04, 1.0),
        _ => (0.14, 2.2),
    };

    let mut joints = Vec::with_capacity(chain.segments.len() + 1);
    joints.push(root);
    let mut cur = root;
    let mut dir = base_dir;
    for (i, seg) in chain.segments.iter().enumerate() {
        let frac = (i as f32 + 1.0) / chain.segments.len().max(1) as f32;
        let wag = (time_sec * wag_freq - frac * 1.4).sin() * wag_amp * frac;
        let droop = lerp(0.08, -0.22, frac);
        if style == "tail-scroll" {
            // The four spans describe a curl in a plane set by the pole.
            // Rotate the plane as one piece to wag without uncoiling the tip.
            let yaw = chain.pole_dir[0].atan2(chain.pole_dir[2]) + wag;
            let curl = if activity == AnimationActivity::Sleeping { 0.59 } else { 1. };
            let pitch = -0.216 + (frac - 0.25) * 5.54 * curl + (time_sec * 2.2 - frac * 2.).sin() * 0.055;
            dir = [yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()];
        } else if style == "tail-plume" {
            let pitch = match activity {
                AnimationActivity::Afraid => -0.42,
                AnimationActivity::Sleeping | AnimationActivity::Resting => -0.19,
                _ => -0.48 * (frac * std::f32::consts::TAU).sin() + 0.64 * frac * frac,
            };
            dir = normalize_or(
                [
                    base_dir[0] + chain.pole_dir[0] * (1. - frac * 0.48) + wag,
                    pitch + 0.12 * (time_sec * 2.4 - frac * 3.6).sin(),
                    base_dir[2] * (1. - 0.62 * frac),
                ],
                base_dir,
            );
        } else {
            dir = normalize_or([dir[0] + wag, dir[1] + droop * 0.35, dir[2]], base_dir);
        }
        cur = add(cur, scale(dir, (seg.length * scale_factor).max(0.03)));
        joints.push(cur);
    }
    joints
}
