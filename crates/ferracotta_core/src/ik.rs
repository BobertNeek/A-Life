//! Engine-agnostic procedural animation & inverse kinematics solver (2-bone analytic + FABRIK).
//!
//! Animates arbitrary creature morphologies (0-leg slither, biped, quadruped, hexapod,
//! multi-armed, long-tailed) deterministically from an `AnimationActivity` state and time phase.

mod authored;
mod sleep;
pub use sleep::sleep_rotation;

use std::f32::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::blueprint::{
    AttachmentAnchor, CreatureBlueprint, LimbChain, ModularAttachment, PartRole, SymmetryMode, MAX_ATTACHMENTS,
};
use crate::math::{
    add, all_finite, cross, distance, dot, len, lerp, lerp3, mirror_x, mul_elem, normalize_or, quat_from_euler_xyz,
    quat_mul, quat_rotate, scale, sub,
};
use crate::sdf::{ResolvedAttachmentPoint, SpineSdf};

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
    let root = if all_finite(root) { root } else { [0.0; 3] };
    let target = if all_finite(target) { target } else { root };
    let l1 = if len1.is_finite() { len1.clamp(1.0e-3, 1.0e4) } else { 1.0e-3 };
    let l2 = if len2.is_finite() { len2.clamp(1.0e-3, 1.0e4) } else { 1.0e-3 };
    let to_target = sub(target, root);
    let raw_dist = len(to_target);
    let dir = normalize_or(to_target, [0.0, -1.0, 0.0]);

    let min_reach = (l1 - l2).abs() + 1.0e-3;
    let max_reach = ((l1 + l2) - 1.0e-3).max(min_reach);
    let d = if raw_dist.is_finite() { raw_dist.clamp(min_reach, max_reach) } else { max_reach };

    // Law of cosines for angle at root between `dir` and upper bone (l1, l2 <= 1e4 avoids f32 overflow).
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

// Procedural cage anchors can end up fully inside a widened torso. Fit the
// shoulder into the surface and wrap the palm around the flank. Project
// horizontally so the arm still follows its usual reach, gait and sleep pose.
fn fit_mitten(body: &SpineSdf, joints: &mut [[f32; 3]], lengths: &[f32], pole: [f32; 3], radius: f32, side: f32) {
    let mut shoulder = joints[0];
    let mut wrist = joints[2];
    let outward = [side, 0., 0.];
    let socket = normalize_or([side, 0., -0.6], outward);
    let palm = normalize_or([side * wrist[0].abs(), 0., (wrist[2] - shoulder[2]) * 0.7], outward);
    // Two steps approximate the curved surface. Leave a third of the
    // shoulder radius embedded to avoid exposing the seam.
    for _ in 0..2 {
        shoulder = add(shoulder, scale(socket, (-radius / 3. - body.eval(shoulder)).clamp(0., radius)));
        wrist = add(wrist, scale(palm, (radius / 3. - body.eval(wrist)).clamp(0., lengths[0] + lengths[1])));
    }
    joints.copy_from_slice(&solve_two_bone_ik(shoulder, wrist, lengths[0], lengths[1], pole));
}

/// General N-segment FABRIK inverse kinematics solver with optional pole guidance.
pub fn solve_fabrik(
    root: [f32; 3],
    segment_lengths: &[f32],
    target: [f32; 3],
    pole_dir: [f32; 3],
    iterations: u8,
) -> Vec<[f32; 3]> {
    let root = if all_finite(root) { root } else { [0.0; 3] };
    let target = if all_finite(target) { target } else { root };
    if segment_lengths.is_empty() {
        return vec![root];
    }
    let clean_len = |l: f32| if l.is_finite() { l.clamp(1.0e-3, 1.0e4) } else { 1.0e-3 };
    if segment_lengths.len() == 2 {
        return solve_two_bone_ik(root, target, clean_len(segment_lengths[0]), clean_len(segment_lengths[1]), pole_dir)
            .to_vec();
    }

    let total_len: f32 = segment_lengths.iter().map(|&l| clean_len(l)).sum();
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
        let seg_len = clean_len(seg_len);
        let step_dir = normalize_or(add(dir, scale(pole, bend)), dir);
        cur = add(cur, scale(step_dir, seg_len));
        joints.push(cur);
    }

    if !dist.is_finite() || dist >= total_len - 1.0e-4 {
        let mut p = root;
        joints[0] = root;
        for (i, &seg_len) in segment_lengths.iter().enumerate() {
            let seg_len = clean_len(seg_len);
            p = add(p, scale(dir, seg_len));
            joints[i + 1] = p;
        }
        return joints;
    }

    let n = joints.len();
    for _ in 0..iterations.max(1) {
        // Backward pass from target to root.
        joints[n - 1] = target;
        for i in (0..n - 1).rev() {
            let seg_len = clean_len(segment_lengths[i]);
            let d = normalize_or(sub(joints[i], joints[i + 1]), [0.0, 1.0, 0.0]);
            joints[i] = add(joints[i + 1], scale(d, seg_len));
        }

        // Forward pass pinning root back in place.
        joints[0] = root;
        for i in 0..n - 1 {
            let seg_len = clean_len(segment_lengths[i]);
            let d = normalize_or(sub(joints[i + 1], joints[i]), [0.0, -1.0, 0.0]);
            joints[i + 1] = add(joints[i], scale(d, seg_len));
        }

        if distance(joints[n - 1], target) < 1.0e-3 {
            break;
        }
    }

    joints
}

/// Solve a locomotion leg chain (`leg-insect` uses a crisp two-stage arthropod arch;
/// all other multi-segment legs use FABRIK with consistent minimum segment clamping).
pub fn solve_leg_chain(
    part_id: &str,
    root: [f32; 3],
    segment_lengths: &[f32],
    target: [f32; 3],
    pole_dir: [f32; 3],
    mirrored: bool,
    iterations: u8,
) -> Vec<[f32; 3]> {
    let clamped: Vec<f32> =
        segment_lengths.iter().map(|&l| if l.is_finite() { l.clamp(0.03, 1.0e4) } else { 0.03 }).collect();
    if part_id == "leg-insect" && clamped.len() == 3 {
        let side = if mirrored { -1.0 } else { 1.0 };
        let lower_span = (clamped[1] + clamped[2]) * 0.94;
        let upper = solve_two_bone_ik(root, target, clamped[0], lower_span, pole_dir);
        let lower_pole = [side * 0.45, 0.15, -0.88];
        let lower = solve_two_bone_ik(upper[1], target, clamped[1], clamped[2], lower_pole);
        return vec![upper[0], upper[1], lower[1], lower[2]];
    }
    solve_fabrik(root, &clamped, target, pole_dir, iterations)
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
    if chain.segments.is_empty() {
        return Vec::new();
    }
    let t_clamped = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let seg_idx = usize::from(*segment_index).min(chain.segments.len() - 1);
    let seg = chain.segments[seg_idx];
    let mean_scale = ((parent.scale[0] + parent.scale[1] + parent.scale[2]) / 3.0).max(0.1);
    let radius = lerp(seg.start_radius, seg.end_radius, t_clamped) * mean_scale;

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
        let center = lerp3(a, b, t_clamped);
        let bone_axis = normalize_or(sub(b, a), [0.0, -1.0, 0.0]);

        let push_point = |dir_in: [f32; 3], is_mirrored: bool, dst: &mut Vec<SolvedLimbAttachmentPoint>| {
            let perp = sub(dir_in, scale(bone_axis, dot(dir_in, bone_axis)));
            let fallback = if bone_axis[0].abs() < 0.9 {
                normalize_or(cross(bone_axis, [1.0, 0.0, 0.0]), [1.0, 0.0, 0.0])
            } else {
                normalize_or(cross(bone_axis, [0.0, 0.0, 1.0]), [0.0, 0.0, 1.0])
            };
            let normal = normalize_or(perp, fallback);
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

/// Resolve any non-limb attachment (`SdfSurface`, `Cage`, `BoneSocket`, `LimbJoint`, or
/// nested `PartSurface` chain) into concrete creature-local surface positions and normals.
pub fn resolve_attachment_points(
    blueprint: &CreatureBlueprint,
    sdf: &SpineSdf,
    pose: &SolvedCreaturePose,
    att: &ModularAttachment,
) -> Vec<ResolvedAttachmentPoint> {
    resolve_attachment_points_inner(blueprint, Some(sdf), pose, att, 0)
}

/// Resolve mounted attachments (`LimbJoint` or `PartSurface` chains rooted in a `LimbJoint`)
/// against the live posed limb bones without constructing a `SpineSdf`.
pub fn resolve_mounted_points(
    blueprint: &CreatureBlueprint,
    pose: &SolvedCreaturePose,
    att: &ModularAttachment,
) -> Vec<ResolvedAttachmentPoint> {
    resolve_attachment_points_inner(blueprint, None, pose, att, 0)
}

/// Walk `PartSurface` ancestors up to the spine-anchored root attachment and return its rest
/// position so a parent head and every child attached to it share the same spine-breathing sample.
pub fn resolve_attachment_root_position(
    blueprint: &CreatureBlueprint,
    sdf: &SpineSdf,
    pose: &SolvedCreaturePose,
    att: &ModularAttachment,
    mirrored: bool,
) -> Option<[f32; 3]> {
    let mut cur = att;
    for _ in 0..=MAX_ATTACHMENTS {
        match cur.anchor {
            AttachmentAnchor::PartSurface { parent_attachment_id, .. } => {
                cur = blueprint.attachments.iter().find(|p| p.id == parent_attachment_id)?;
            }
            _ => {
                let pts = resolve_attachment_points(blueprint, sdf, pose, cur);
                return pts.iter().find(|p| p.mirrored == mirrored).or_else(|| pts.first()).map(|p| p.position);
            }
        }
    }
    None
}

fn resolve_attachment_points_inner(
    blueprint: &CreatureBlueprint,
    sdf: Option<&SpineSdf>,
    pose: &SolvedCreaturePose,
    att: &ModularAttachment,
    depth: usize,
) -> Vec<ResolvedAttachmentPoint> {
    if depth > MAX_ATTACHMENTS {
        return Vec::new();
    }
    match &att.anchor {
        AttachmentAnchor::LimbJoint { .. } => resolve_limb_joint_points(blueprint, pose, &att.anchor, att.symmetry)
            .into_iter()
            .map(|p| ResolvedAttachmentPoint {
                position: p.position,
                normal: p.normal,
                spine_segment: 0,
                mirrored: p.mirrored,
            })
            .collect(),
        AttachmentAnchor::PartSurface {
            parent_attachment_id,
            local_offset,
            local_normal,
            embed_depth,
            parent_mirrored,
        } => {
            let Some(parent) = blueprint.attachments.iter().find(|p| p.id == *parent_attachment_id && p.id != att.id)
            else {
                return Vec::new();
            };
            let parent_points = resolve_attachment_points_inner(blueprint, sdf, pose, parent, depth + 1);
            if parent_points.is_empty() {
                return Vec::new();
            }
            let parent_is_paired = parent_points.len() >= 2;
            let z_s = if att.scale[2].is_finite() { att.scale[2].clamp(0.25, 2.5) } else { 1.0 };
            let embed = if embed_depth.is_finite() { *embed_depth } else { 0.0 } * z_s;
            let inv_s = parent.scale.map(|s| 1.0 / s.max(1.0e-4));
            let base_off = *local_offset;
            let base_nrm = normalize_or(*local_normal, [0.0, 0.0, 1.0]);
            let mut out = Vec::new();
            let push_one = |ppt: ResolvedAttachmentPoint,
                            loc_off: [f32; 3],
                            loc_nrm: [f32; 3],
                            child_mirrored: bool,
                            dst: &mut Vec<ResolvedAttachmentPoint>| {
                let mut pe = parent.rotation_xyz;
                if ppt.mirrored {
                    pe[1] = -pe[1];
                    pe[2] = -pe[2];
                }
                let q_p = sdf
                    .and_then(|s| crate::regions::region_rotation(blueprint, s, parent))
                    .unwrap_or_else(|| quat_mul(parent.frame_quat(ppt.normal), quat_from_euler_xyz(pe)));
                let surface = add(ppt.position, quat_rotate(q_p, mul_elem(loc_off, parent.scale)));
                let world_n = normalize_or(quat_rotate(q_p, mul_elem(loc_nrm, inv_s)), ppt.normal);
                let pos = sub(surface, scale(world_n, embed));
                dst.push(ResolvedAttachmentPoint {
                    position: pos,
                    normal: world_n,
                    spine_segment: ppt.spine_segment,
                    mirrored: child_mirrored,
                });
            };
            if parent_is_paired {
                for ppt in parent_points {
                    if att.symmetry == SymmetryMode::Single && ppt.mirrored != *parent_mirrored {
                        continue;
                    }
                    let (off, nrm) =
                        if ppt.mirrored { (mirror_x(base_off), mirror_x(base_nrm)) } else { (base_off, base_nrm) };
                    push_one(ppt, off, nrm, ppt.mirrored, &mut out);
                }
            } else {
                let ppt = parent_points[0];
                match att.symmetry {
                    SymmetryMode::BilateralX => {
                        push_one(ppt, base_off, base_nrm, false, &mut out);
                        push_one(ppt, mirror_x(base_off), mirror_x(base_nrm), true, &mut out);
                    }
                    SymmetryMode::Centerline => {
                        let off = [0.0, base_off[1], base_off[2]];
                        let nrm = normalize_or([0.0, base_nrm[1], base_nrm[2]], [0.0, 0.0, 1.0]);
                        push_one(ppt, off, nrm, ppt.mirrored, &mut out);
                    }
                    SymmetryMode::Single => {
                        push_one(ppt, base_off, base_nrm, ppt.mirrored, &mut out);
                    }
                }
            }
            out
        }
        _ => sdf.map_or_else(Vec::new, |sdf| sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale)),
    }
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
    solve_with_sleep(
        blueprint,
        activity,
        time_sec,
        speed,
        ground_y,
        if activity == AnimationActivity::Sleeping { 1. } else { 0. },
    )
}

/// As above, with a continuous sleep blend for hosts animating a change of activity.
pub fn solve_with_sleep(
    blueprint: &CreatureBlueprint,
    activity: AnimationActivity,
    time_sec: f32,
    speed: f32,
    ground_y: f32,
    sleep: f32,
) -> SolvedCreaturePose {
    solve_with_skin(blueprint, activity, time_sec, speed, ground_y, sleep, None)
}

/// Use the host's actual skin palette for floor contact, including keyed
/// animation and manual grip. The surface and palette must match this form.
pub fn solve_with_skin(
    blueprint: &CreatureBlueprint,
    activity: AnimationActivity,
    time_sec: f32,
    speed: f32,
    ground_y: f32,
    sleep: f32,
    posed: Option<(&crate::rig::GroundSurface, &[crate::rig::Transform])>,
) -> SolvedCreaturePose {
    let sleep = if sleep.is_finite() { sleep.clamp(0., 1.) } else { 0. };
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

    let seated = leg_attachment_count <= 2;
    if sleep > 0. {
        sleep::bow(&mut spine_positions, seated, sleep);
    }
    let mut root_rotation_xyz = match activity {
        AnimationActivity::Sleeping => [0.; 3],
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
    // Measure support in the posed frame. Imported cages can end well above the visible feet.
    if let Some((rig, source)) = blueprint.design.rig.as_deref().zip(blueprint.design.source.as_deref()) {
        let authored = activity == AnimationActivity::Moving && rig.walk_cycle().is_some();
        if authored {
            // An authored stride includes the root pose and sets its own period.
            // A second procedural lean would lift the feet and pop at the seam.
            root_rotation_xyz = [0.; 3];
        }
        // Growth can change a pair of leg lengths even when the keys are
        // unchanged. Keep the artist's original stance on the fitted form.
        if !authored || nodes != source.rest {
            rig.balance_stance(source, nodes, activity, t, posed, &mut root_rotation_xyz);
        }
    }
    let [x, y, z, w] = crate::math::quat_from_euler_xyz(root_rotation_xyz);
    let up = crate::math::quat_rotate([-x, -y, -z, w], [0., 1., 0.]);
    let mut lowest_point_y = f32::INFINITY;
    if let Some(body) = blueprint
        .design
        .source
        .as_ref()
        .filter(|s| nodes.len() >= 2 && (!s.contacts.is_empty() || blueprint.design.rig.is_some()))
    {
        if let Some(rig) = &blueprint.design.rig {
            lowest_point_y = rig.support(body, nodes, up, activity, t, posed);
        } else {
            for p in body.contact_points() {
                let (bind, _, index, t) = body.bind_point(p, nodes);
                let delta = |i: usize| sub(spine_positions[i], nodes[i].position);
                let posed = add(bind, lerp3(delta(index), delta(index + 1), t));
                lowest_point_y = lowest_point_y.min(dot(posed, up));
            }
        }
    } else {
        for (p, n) in spine_positions.iter().zip(nodes) {
            let (s, c) = n.roll_rad.sin_cos();
            let local = [up[0] * c - up[2] * s, up[1], up[0] * s + up[2] * c];
            let extent = n.radius * len(crate::math::mul_elem(local, n.stretch));
            lowest_point_y = lowest_point_y.min(dot(*p, up) - extent);
        }
    }

    // Rest the pelvis or belly on the ground, independent of attachment order.
    let bed = lowest_point_y;
    let mut posed_torso = None;
    for att in &blueprint.attachments {
        let Some(chain) = &att.limb_chain else {
            if let Some(source) = att.design.source.as_ref().filter(|s| !s.contacts.is_empty()) {
                use crate::math::{mul_elem, quat_from_euler_xyz, quat_mul, quat_rotate};
                let (lo, hi) = source
                    .contact_points()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(v[2]), b.max(v[2])));
                for point in sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale) {
                    let mut euler = att.rotation_xyz;
                    if point.mirrored {
                        euler[1] *= -1.;
                        euler[2] *= -1.;
                    }
                    let mut q = quat_mul(att.frame_quat(point.normal), quat_from_euler_xyz(euler));
                    if sleep > 0. {
                        q = quat_mul(sleep_rotation(att, point.position[0], sleep), q);
                    }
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

            // Directions are stored in a single, unrotated side of the
            // attachment. Reapply the current scale, socket and rotation here
            // so an edited limb survives growth, mirroring and animation.
            let directions = &att.design.joint_directions;
            let rest = if !directions.is_empty() && directions.len() == seg_lengths.len() {
                let mut joints = vec![root];
                let mut p = root;
                for (&dir, &length) in directions.iter().zip(&seg_lengths) {
                    p = add(p, scale(if pt.mirrored { mirror_x(dir) } else { dir }, length));
                    joints.push(p);
                }
                Some(joints)
            } else {
                None
            };
            let authored_tip = rest.as_ref().and_then(|j| j.last()).copied();
            let mut joints = match att.role {
                PartRole::LocomotionLimb => {
                    // Alternate phase across left/right and front/back pairs (biped/quadruped/hexapod).
                    let pair_idx = leg_ordinal / 2;
                    let side_phase = if pt.mirrored { 0.5 } else { 0.0 };
                    let pair_phase = (pair_idx as f32) * 0.5;
                    let gait_phase = (t * walk_freq / TAU + side_phase + pair_phase).fract() * TAU;
                    leg_ordinal += 1;

                    // Solve in creature space. A new leg on a low torso
                    // must have room to unfold below the old floor. Apply
                    // ground_y once, after all contact points are known.
                    let stance_y = root[1] - total_len * 0.86;
                    let splay = if att.part_id == "leg-insect" { 0.36 } else { 0.18 };
                    let rest_foot =
                        authored_tip.unwrap_or([root[0] + pt.normal[0] * total_len * splay, stance_y, root[2]]);

                    let target = match activity {
                        AnimationActivity::Moving => {
                            let stride = total_len * 0.34 * spd.max(0.55);
                            let lift = gait_phase.sin().max(0.0) * total_len * 0.22;
                            // Forward is -Z. Swing from behind the hip to the front while lifted.
                            [rest_foot[0], rest_foot[1] + lift, rest_foot[2] + gait_phase.cos() * stride]
                        }
                        AnimationActivity::Resting => {
                            [rest_foot[0], root[1] - total_len * 0.45, rest_foot[2] - total_len * 0.35]
                        }
                        AnimationActivity::Afraid => {
                            [rest_foot[0], rest_foot[1] + (gait_phase * 2.0).sin().abs() * 0.04, rest_foot[2]]
                        }
                        _ => rest_foot,
                    };

                    if let Some(joints) = rest.filter(|_| target == rest_foot) {
                        joints
                    } else {
                        solve_leg_chain(&att.part_id, root, &seg_lengths, target, pole, pt.mirrored, 6)
                    }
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
                            let center = authored_tip
                                .unwrap_or_else(|| add(root, [side_sign * total_len * 0.22, -total_len * 0.62, 0.]));
                            add(center, [0., 0., -swing * total_len * 0.38])
                        }
                        AnimationActivity::Afraid => {
                            add(root, [side_sign * total_len * 0.16, total_len * 0.12, -total_len * 0.55])
                        }
                        _ if att.part_id == "arm-relaxed" => add(
                            root,
                            [
                                side_sign * total_len * (0.229 + 0.052 * (2. * t).sin()),
                                -total_len * 0.54,
                                -total_len * 0.51,
                            ],
                        ),
                        _ if att.part_id == "arm-mitten" => add(
                            root,
                            [
                                side_sign * total_len * (-0.016 + 0.049 * (2. * t).sin()),
                                -total_len * 0.507,
                                -total_len * 0.534,
                            ],
                        ),
                        _ => add(
                            root,
                            [
                                side_sign * total_len * (0.26 + 0.022 * (t * 1.87 + side_sign).sin()),
                                -total_len * 0.875,
                                -total_len * 0.18 + (t * 1.8).sin() * 0.03 * side_sign,
                            ],
                        ),
                    };
                    if let Some(joints) = rest.filter(|_| {
                        matches!(
                            activity,
                            AnimationActivity::Idle
                                | AnimationActivity::Curious
                                | AnimationActivity::Hurt
                                | AnimationActivity::Resting
                                | AnimationActivity::Sleeping
                        ) || activity == AnimationActivity::Signaling && pt.mirrored
                    }) {
                        joints
                    } else {
                        solve_fabrik(root, &seg_lengths, target, pole, 6)
                    }
                }
                _ if rest.is_some() => {
                    let mut joints = rest.unwrap();
                    if activity == AnimationActivity::Moving && att.role == PartRole::Tail {
                        let mut parent = root;
                        for (i, j) in (1..joints.len()).enumerate() {
                            let offset = sub(joints[j], parent);
                            parent = joints[j];
                            let angle = 0.19 * (t * walk_freq - 0.5 * i as f32).sin();
                            let q = crate::math::quat_from_euler_xyz([0., angle, 0.]);
                            joints[j] = add(joints[j - 1], crate::math::quat_rotate(q, offset));
                        }
                    }
                    joints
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
            if sleep > 0. && bed.is_finite() && !seg_lengths.is_empty() {
                let side = if root[0] < 0. || (root[0] == 0. && pt.mirrored) { -1. } else { 1. };
                let ankle = bed
                    + chain.segments.last().unwrap().end_radius
                        * mean_scale
                        * att.design.tip_transform.map_or(1., |tip| tip.scale);
                let folded = match att.role {
                    PartRole::LocomotionLimb if seated => {
                        let target = [root[0] + side * total_len * 0.13, ankle, root[2] - total_len * 0.79];
                        solve_fabrik(root, &seg_lengths, target, [side * 0.18, 1., -0.2], 8)
                    }
                    PartRole::LocomotionLimb => sleep::tuck(root, &seg_lengths, ankle, side, directions),
                    PartRole::ManipulatorLimb => {
                        let target = [
                            root[0] * 0.78,
                            (root[1] - total_len * 0.65).max(ankle + total_len * 0.2),
                            root[2] - total_len * 0.52,
                        ];
                        solve_fabrik(root, &seg_lengths, target, [side * 0.7, -0.7, 0.45], 8)
                    }
                    PartRole::Tail => sleep::curl(&joints, &seg_lengths, chain, mean_scale, bed, side),
                    _ => Vec::new(),
                };
                if !folded.is_empty() {
                    sleep::blend(&mut joints, &folded, sleep);
                }
            }
            if att.role == PartRole::ManipulatorLimb
                && att.part_id == "arm-mitten"
                && att.symmetry == SymmetryMode::BilateralX
                && matches!(att.anchor, AttachmentAnchor::Cage { .. })
                && blueprint.design.rig.is_none()
                && att.design.is_empty()
                && att.rotation_xyz == [0.; 3]
                && seg_lengths.len() == 2
            {
                let radius = chain.segments[0].start_radius * mean_scale;
                if sample.distance < -radius {
                    let body = posed_torso.get_or_insert_with(|| {
                        let mut posed = nodes.to_vec();
                        for (node, position) in posed.iter_mut().zip(&spine_positions) {
                            node.position = *position;
                        }
                        SpineSdf::new(posed, sdf.smooth_k())
                    });
                    let side = if pt.position[0] < 0. { -1. } else { 1. };
                    fit_mitten(body, &mut joints, &seg_lengths, pole, radius, side);
                }
            }
            // A bent ankle, elbow or tail can be lower than the final
            // joint. Measure support after rotation, including both sides.
            for (i, (&joint, segment)) in joints.iter().skip(1).zip(&chain.segments).enumerate() {
                let mut radius = segment.end_radius * mean_scale.clamp(0.15, 4.);
                if sleep > 0. && att.role == PartRole::LocomotionLimb && i + 1 == chain.segments.len() {
                    radius *= lerp(1., att.design.tip_transform.map_or(1., |tip| tip.scale), sleep);
                }
                lowest_point_y = lowest_point_y.min(dot(joint, up) - radius);
            }

            limbs.push(SolvedLimbPose { attachment_id: att.id, mirrored: pt.mirrored, role: att.role, joints });
        }
    }

    let ground_y = if ground_y.is_finite() { ground_y } else { 0.0 };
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
        } else if matches!(style, "tail-tide" | "tail-brush") {
            // Sample the same arc after the player inserts or removes a joint.
            let turns =
                if style == "tail-tide" { [-0.13, 0.17, 0.66, 1.28, 1.77] } else { [-0.31, 0.41, 1.43, 1.86, 0.47] };
            let step = i as f32 * 4. / (chain.segments.len() - 1).max(1) as f32;
            let j = (step as usize).min(3);
            let lift =
                if matches!(activity, AnimationActivity::Resting | AnimationActivity::Sleeping) { 0.61 } else { 1. };
            let pitch =
                lerp(turns[j], turns[j + 1], step - j as f32) * lift + 0.068 * (time_sec * 2.63 - frac * 2.7).sin();
            let yaw = chain.pole_dir[0].atan2(chain.pole_dir[2]) + wag;
            dir = [yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()];
        } else if style == "tail-plume" {
            let pitch = match activity {
                AnimationActivity::Afraid => -0.42,
                AnimationActivity::Sleeping | AnimationActivity::Resting => -0.19,
                _ => lerp(-0.14, 0.58, frac) - 0.14 * (frac * std::f32::consts::PI).sin(),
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

#[test]
fn low_hips_can_accept_full_length_legs_and_floor_height_only_moves_the_root() {
    use crate::{topology, PartCatalog};
    let mut bp = CreatureBlueprint::preset_serpent();
    let catalog = PartCatalog::starter_library();
    let leg = catalog.get("leg-stout").unwrap();
    let id = topology::place(
        &mut bp,
        leg,
        None,
        AttachmentAnchor::SdfSurface {
            spine_segment: 3,
            t: 0.5,
            radial_dir: [1., 0., 0.],
            embed_depth: leg.default_embed_depth,
        },
        SymmetryMode::BilateralX,
    )
    .unwrap();
    let solve = |bp: &CreatureBlueprint, floor| solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., floor);
    let flat = solve(&bp, 0.);
    let raised = solve(&bp, 3.);
    assert_eq!(raised.limbs, flat.limbs);
    assert!((raised.root_y_offset - flat.root_y_offset - 3.).abs() < 1e-5);
    for leg in flat.limbs.iter().filter(|l| l.attachment_id == id) {
        assert!(leg.joints[0][1] - leg.joints.last().unwrap()[1] > 0.33);
    }
    let leg = bp.attachments.iter_mut().find(|a| a.id == id).unwrap();
    leg.design.joint_directions = vec![[0., -1., 0.], [0., 0.8, 0.6]];
    leg.role = PartRole::ManipulatorLimb;
    let posed = solve(&bp, 0.);
    let elbow = posed.limbs.iter().find(|l| l.attachment_id == id).unwrap().joints[1];
    assert!(elbow[1] + posed.root_y_offset >= 0.1049);
}
