//! Keep the entry heading while a followed creature turns. If it walks behind
//! a boulder, orbit just far enough to keep the foreground off its body.
use super::*;

#[derive(Component)]
pub(super) struct Boulder;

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
    rocks: impl Iterator<Item = impl Iterator<Item = Vec3>>,
) -> f32 {
    let reach = Vec2::new(eye.x, eye.z).length();
    let along = Vec3::new(eye.x, 0., eye.z) / reach.max(0.001);
    let across = along.cross(Vec3::Y);
    let mut turn = 0_f32;
    for rock in rocks {
        let (mut left, mut right) = (f32::INFINITY, f32::NEG_INFINITY);
        for point in rock {
            let p = point - body;
            let depth = p.dot(along);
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
        if left < 0. && right > 0. {
            let (a, b) = (left.atan(), right.atan());
            let avoid = if (a - previous).abs() < (b - previous).abs() {
                a
            } else {
                b
            };
            if avoid.abs() > turn.abs() {
                turn = avoid;
            }
        }
    }
    turn.clamp(-1.18, 1.18)
}

pub(super) fn steer(
    mut lens: Transform,
    body: Vec3,
    shown: f32,
    turn: &mut f32,
    desired: f32,
    dt: f32,
) -> Transform {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_steers_away_from_low_foreground_on_either_side() {
        let eye = Vec3::new(3.18, 1.08, 0.);
        let side = |z| {
            clearance(
                eye,
                Vec3::ZERO,
                1.,
                0.,
                [vec![Vec3::new(1., 0.42, z), Vec3::new(1., 0.55, 2. * z)].into_iter()].into_iter(),
            )
        };
        assert!(side(-0.2) > 0.);
        assert_eq!(side(-0.2), -side(0.2));
        assert_eq!(side(0.6), 0.);
        let outside = [
            Vec3::new(-1., 1., 0.),
            Vec3::new(4., 1., 0.),
            Vec3::new(2., 0.1, 0.),
            Vec3::new(0.9, 3., 0.),
        ];
        assert_eq!(
            clearance(eye, Vec3::ZERO, 1., 0., [outside.into_iter()].into_iter()),
            0.
        );
    }

    #[test]
    fn portrait_orbit_preserves_focus_and_returns_to_entry_angle() {
        let body = Vec3::new(85.5, 10.22, 176.99);
        let focus = body + Vec3::Y * 0.73;
        let lens = field_portrait(island::field_view(body), body, 0., 1., 1.);
        let mut turn = 0.;
        let first = steer(lens, body, 1., &mut turn, 0.55, 1. / 60.);
        assert!(turn > 0. && turn < 0.032 && first.translation.z > lens.translation.z);
        assert!(first.forward().dot((focus - first.translation).normalize()) > 0.99999);
        assert!(
            (first.translation.distance(body) - lens.translation.distance(body)).abs() < 0.0001
        );
        for _ in 0..120 {
            steer(lens, body, 1., &mut turn, 0., 1. / 60.);
        }
        assert!(turn.abs() < 0.0001);
    }
}
