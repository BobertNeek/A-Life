//! Settle the creature about the hips and preserve the length of each bone.
use super::*;

type Point = [f32; 3];

/// Bend rising neck segments forward, leaving the back and pelvis in place.
pub(super) fn bow(spine: &mut [Point], seated: bool, amount: f32) {
    let Some(&first) = spine.first() else { return };
    let mut prev = first;
    let mut posed = first;
    let count = spine.len() as f32;
    for (i, p) in spine.iter_mut().enumerate().skip(1) {
        let mut d = sub(*p, prev);
        prev = *p;
        let rise = (d[1] / len(d).max(0.001)).clamp(0., 1.);
        let bend = if seated { 0.45 * i as f32 / count } else { 0.97 };
        let (s, c) = (-amount * rise * bend).sin_cos();
        [d[1], d[2]] = [c * d[1] - s * d[2], s * d[1] + c * d[2]];
        posed = add(posed, d);
        *p = posed;
    }
}

/// Use the same shoulder, neck and tail motion for rendering and contact landmarks.
pub fn sleep_rotation(part: &ModularAttachment, x: f32, amount: f32) -> [f32; 4] {
    if part.role == PartRole::Tail {
        return quat_from_euler_xyz([-0.63 * amount, 0.35 * amount, 0.]);
    }
    if part.design.tag.as_ref().is_some_and(|tag| matches!(tag.kind.as_str(), "Head" | "Face")) {
        return quat_from_euler_xyz([-0.23 * amount, 0., 0.]);
    }
    if part.role != PartRole::WingOrFin {
        return [0., 0., 0., 1.];
    }
    let side = (x / 0.06).clamp(-1., 1.);
    quat_mul(
        quat_from_euler_xyz([0., -side * 0.51 * amount, 0.]),
        quat_from_euler_xyz([-0.39 * side.abs() * amount, 0., -side * 0.32 * amount]),
    )
}

/// Keep the authored knee/hock bend directions. Lay the last segment along
/// the floor instead of trying to reach a point directly under the hip.
pub(super) fn tuck(root: Point, lengths: &[f32], ankle: f32, side: f32, dirs: &[Point]) -> Vec<Point> {
    let mut out = vec![root];
    let mut p = root;
    for (i, &length) in lengths.iter().enumerate() {
        let remaining = lengths.len() - i;
        let drop = if remaining == 1 { 0. } else { (remaining - 1) as f32 * 0.075 * length };
        let dy = (ankle + drop - p[1]).clamp(-0.92 * length, 0.92 * length);
        let span = (length * length - dy * dy).sqrt();
        let forward = dirs.get(i).map_or(i % 2 == 0, |d| d[2] <= 0.);
        let reach = if forward || remaining == 1 { -1. } else { 1. };
        let splay = if i == 0 {
            0.62
        } else if remaining == 1 {
            -0.12
        } else {
            0.14
        };
        let axis = normalize_or([splay * side, 0., reach], [0., 0., -1.]);
        p = add(p, [axis[0] * span, dy, axis[2] * span]);
        out.push(p);
    }
    out
}

pub(super) fn curl(
    joints: &[Point],
    lengths: &[f32],
    chain: &LimbChain,
    size: f32,
    floor: f32,
    side: f32,
) -> Vec<Point> {
    let mut p = joints[0];
    let mut out = vec![p];
    let start = sub(joints[1], p);
    let yaw = start[0].atan2(start[2]);
    for (i, &length) in lengths.iter().enumerate() {
        let angle = yaw + side * 1.95 * (i as f32 / lengths.len() as f32);
        let dy = (floor + chain.segments[i].end_radius * size - p[1]).clamp(-length * 0.39, length * 0.39);
        let span = (length * length - dy * dy).sqrt();
        p = add(p, [angle.sin() * span, dy, angle.cos() * span]);
        out.push(p);
    }
    out
}

/// Interpolate directions so knees and elbows never shorten during settling.
pub(super) fn blend(joints: &mut [Point], folded: &[Point], amount: f32) {
    let mut prev = joints[0];
    for i in 1..joints.len() {
        let a = sub(joints[i], prev);
        let b = sub(folded[i], folded[i - 1]);
        prev = joints[i];
        let dir = normalize_or(lerp3(a, b, amount), normalize_or(b, [0., -1., 0.]));
        joints[i] = add(joints[i - 1], scale(dir, len(a)));
    }
}
