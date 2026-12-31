//! Keep the entry heading while a followed creature turns. If it walks behind
//! a boulder, orbit just far enough to keep the foreground off its body.
use super::*;

#[derive(Component)]
pub(super) struct Boulder;

#[derive(Clone, Copy)]
pub(super) struct Framing {
    pub size: f32,
    pub reach: f32,
}

impl From<f32> for Framing {
    fn from(size: f32) -> Self {
        Self { size, reach: 3.18 * size }
    }
}

pub(super) struct Portrait {
    pub id: WorldEntityId,
    pub heading: f32,
    pub shown: f32,
    pub turn: f32,
}

// A single bounding box would also hide the gaps between the stones in each
// cluster. Project the nearby surface samples into the horizontal camera plane
// instead. No scene-wide ray casts or triangle intersections during follow.
pub(super) fn clearance(
    eye: Vec3,
    body: Vec3,
    size: f32,
    previous: f32,
    rocks: impl Iterator<Item = impl Iterator<Item = Vec3> + Clone>,
) -> f32 {
    let reach = Vec2::new(eye.x, eye.z).length();
    let along = Vec3::new(eye.x, 0., eye.z) / reach.max(0.001);
    let mut turn = 0_f32;
    for rock in rocks {
        let edges = |forward: Vec3| {
            let across = forward.cross(Vec3::Y);
            let (mut left, mut right) = (f32::INFINITY, f32::NEG_INFINITY);
            for point in rock.clone() {
                let p = point - body;
                let depth = p.dot(forward);
                if depth <= 0. || depth > reach + 0.18 {
                    continue;
                }
                let t = depth / reach;
                if p.y < eye.y * t - size * 0.08 || p.y > eye.y * t + size * 1.6 {
                    continue;
                }
                // Protect the shoulders near the subject and the near plane at the lens.
                let width = size * (0.52 - 0.31 * t);
                let side = p.dot(across);
                let d = depth.max(size * 0.36);
                left = left.min((side - width) / d);
                right = right.max((side + width) / d);
            }
            (left < 0. && right > 0.).then(|| (left.atan(), right.atan()))
        };
        let Some((a, b)) = edges(along) else { continue };
        let mut avoid = if (a - previous).abs() < (b - previous).abs() { a } else { b };
        // A large orbit exposes points previously behind the subject or
        // below the sightline. Reproject only this rock, staying on the
        // chosen side. Two refinements account for the changing margin
        // as the shoulder gets closer to the lens axis.
        let weight = ((avoid.abs() - 0.35) / 0.4).clamp(0., 1.);
        if weight > 0. {
            let mut angle = avoid;
            for _ in 0..2 {
                let Some((left, right)) = edges(Quat::from_rotation_y(-angle) * along) else {
                    break;
                };
                angle += if angle < 0. { left } else { right };
            }
            avoid += weight * (angle - avoid);
        }
        if avoid.abs() > turn.abs() {
            turn = avoid;
        }
    }
    turn.clamp(-2., 2.)
}

pub(super) fn steer(mut lens: Transform, body: Vec3, shown: f32, turn: &mut f32, desired: f32, dt: f32) -> Transform {
    // Open the view promptly, then ease back more slowly as the rock recedes.
    let dt = dt.min(0.1);
    let rate = if desired.abs() > turn.abs() { 10. } else { 4. };
    let step = (desired - *turn) * (1. - (-rate * dt).exp());
    *turn += step.clamp(-1.9 * dt, 1.9 * dt);
    let t = ((shown - 0.5) / 0.36).clamp(0., 1.);
    let orbit = Quat::from_rotation_y(-*turn * t * t * (3. - 2. * t));
    lens.translation = body + orbit * (lens.translation - body);
    lens.rotation = orbit * lens.rotation;
    lens
}

