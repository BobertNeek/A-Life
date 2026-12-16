//! Presentation samples between two observations of the persisted wildlife.
use super::super::motion_clock::MotionStep;
use alife_world::WildlifeKind::{self, *};
use bevy::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct Target {
    pub tick: u64,
    pub kind: WildlifeKind,
    pub pose: Transform,
    pub swim: f32,
    pub leap: f32,
    pub carried: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Sample {
    pub pose: Transform,
    pub swim: f32,
    pub leap: f32,
    phase: f32,
    weight: f32,
}

pub(super) struct Track {
    start: Sample,
    current: Sample,
    carried: bool,
}

impl Track {
    pub(super) fn new(target: Target) -> Self {
        let current = Sample {
            pose: target.pose,
            swim: target.swim,
            leap: target.leap,
            ..default()
        };
        Self {
            start: current,
            current,
            carried: target.carried,
        }
    }

    pub(super) fn advance(&mut self, target: Target, step: MotionStep) -> Sample {
        if step.changed {
            self.start = self.current;
        }
        let start = self.start;
        let delta = target.pose.translation - start.pose.translation;
        // Spawn, a new home, a handoff and a restored save are cuts. In
        // particular a held critter must stay attached to the hand.
        if step.reset || target.carried || self.carried || delta.length_squared() > 1.0 {
            *self = Self::new(target);
            return self.current;
        }
        let t = step.fraction;
        let distance = delta.xz().length();
        let moving = if distance > 0.0001 { 1. } else { 0. };
        let mut pose = if t >= 1. {
            target.pose
        } else {
            Transform {
                translation: start.pose.translation.lerp(target.pose.translation, t),
                rotation: start.pose.rotation.slerp(target.pose.rotation, t),
                ..target.pose
            }
        };
        // A single committed observation can reverse an animal's course.
        // Limit the visible turn even after positional interpolation ends.
        let previous = self.current.pose.rotation;
        let angle = previous.angle_between(pose.rotation);
        if step.frame_seconds == 0. {
            pose.rotation = previous;
        } else if angle > 0.001 {
            let travel =
                (3.1 * step.frame_seconds).min(angle * (1. - (-step.frame_seconds / 0.065).exp()));
            pose.rotation = previous.slerp(pose.rotation, travel / angle);
        }
        self.current = Sample {
            pose,
            swim: start.swim + (target.swim - start.swim) * t,
            leap: start.leap + (target.leap - start.leap) * t,
            weight: start.weight + (moving - start.weight) * t,
            phase: (start.phase + distance * t / stride(target.kind)).fract(),
        };
        let mut sample = self.current;
        if target.kind == MeadowHopper {
            // The hopper is grounded in the world. Add the arc only to
            // the displayed copy so it never feeds back into the next hop.
            sample.leap = (sample.phase * std::f32::consts::PI).sin() * sample.weight;
            sample.pose.translation.y += sample.leap * 0.16;
        }
        sample
    }
}

// Metres per full cycle. The stance covers half this distance, split
// evenly in front of and behind the authored sole.
fn stride(kind: WildlifeKind) -> f32 {
    match kind {
        BristleBoar => 0.54,
        RiverOtter => 0.56,
        MeadowBunny => 0.27,
        MossTortoise => 0.24,
        PondFrog => 0.105,
        TideCrab => 0.17,
        DewBeetle => 0.076,
        MeadowHopper => 0.48,
        _ => 1.,
    }
}

impl Sample {
    pub(super) fn foot(self, kind: WildlifeKind, leg: usize) -> Transform {
        let front = leg < 2;
        if kind == MeadowHopper {
            let reach = if front { -0.012 } else { 0.027 };
            return Transform::from_xyz(reach * self.leap, 0.01 * self.leap, 0.);
        }
        // Opposite pairs alternate. Plant backwards exactly as far as
        // the body moved, then bring the foot forward clear of the ground.
        let opposite = front == (leg % 2 == 0);
        let phase = (self.phase + if opposite { 0.5 } else { 0. }).fract();
        let (reach, lift) = if phase < 0.5 {
            (0.25 - phase, 0.)
        } else {
            let swing = (phase - 0.5) * 2.;
            let arc = 4. * swing * (1. - swing);
            (
                // Match the planted foot's velocity at both ends of the arc.
                swing * swing * (3. - 2. * swing) - 0.5 * swing - 0.25,
                arc * arc * 0.105,
            )
        };
        let forward = if kind == TideCrab {
            Vec3::Z
        } else {
            Vec3::NEG_X
        };
        let mut offset = (forward * reach + Vec3::Y * lift) * (stride(kind) * self.weight);
        if kind == PondFrog {
            let extension = if front { -0.018 } else { 0.043 };
            offset = offset.lerp(Vec3::X * extension, self.leap);
        }
        Transform::from_translation(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(kind: WildlifeKind) -> Target {
        Target {
            tick: 1,
            kind,
            pose: Transform::IDENTITY,
            swim: 0.,
            leap: 0.,
            carried: false,
        }
    }

    fn step(changed: bool, fraction: f32) -> MotionStep {
        MotionStep {
            frame_seconds: 1. / 60.,
            changed,
            reset: false,
            fraction,
            tick: fraction,
            committed_seconds: 0.05,
            stalled: false,
        }
    }

    #[test]
    fn planted_diagonals_cancel_travel_then_settle_when_blocked() {
        for kind in [
            BristleBoar,
            RiverOtter,
            MeadowBunny,
            MossTortoise,
            PondFrog,
            TideCrab,
            DewBeetle,
        ] {
            let mut observation = target(kind);
            let mut track = Track::new(observation);
            let forward = if kind == TideCrab {
                Vec3::Z
            } else {
                Vec3::NEG_X
            };
            observation.pose.translation = forward * stride(kind) * 0.1;
            let a = track.advance(observation, step(true, 1.));
            observation.pose.translation *= 3.;
            let b = track.advance(observation, step(true, 1.));
            let foot = |s: Sample, leg| s.pose.translation + s.foot(kind, leg).translation;
            for leg in [1, 2] {
                assert!(foot(a, leg).distance(foot(b, leg)) < 1e-6, "{kind:?}");
                assert_eq!(foot(b, leg).y, 0.);
            }
            assert!(foot(b, 0).y > 0. && foot(b, 3).y > 0.);
            let still = track.advance(observation, step(true, 1.));
            for leg in 0..4 {
                assert_eq!(still.foot(kind, leg), Transform::IDENTITY);
            }
        }
    }

    #[test]
    fn roots_turn_the_short_way_and_match_joint_time_at_any_frame_rate() {
        let mut bird = target(CoastalGull);
        bird.pose.rotation = Quat::from_rotation_y(3.);
        let mut track = Track::new(bird);
        bird.pose.rotation = Quat::from_rotation_y(-3.);
        bird.pose.translation.x = 0.2;
        let halfway = track.advance(bird, step(true, 0.5));
        let travel = halfway
            .pose
            .rotation
            .angle_between(Quat::from_rotation_y(3.));
        assert!(travel > 0. && travel < 0.053);
        assert!((halfway.pose.rotation * Vec3::X).distance(Vec3::NEG_X) < 0.14);
        assert_eq!(halfway.pose.translation.x, 0.1);
        let paused = MotionStep {
            frame_seconds: 0.,
            ..step(false, 0.5)
        };
        assert_eq!(track.advance(bird, paused).pose, halfway.pose);
        for _ in 0..60 {
            track.advance(bird, step(false, 1.));
        }
        assert_eq!(track.current.pose, bird.pose);
    }

    #[test]
    fn hopper_cannot_accumulate_lift_or_hop_in_a_hand() {
        let mut hopper = target(MeadowHopper);
        let mut track = Track::new(hopper);
        hopper.pose.translation.x = 0.24;
        let up = track.advance(hopper, step(true, 1.));
        assert!(up.pose.translation.y > 0.15);
        hopper.pose.translation.x = 0.48;
        assert_eq!(track.advance(hopper, step(true, 1.)).pose, hopper.pose);
        hopper.carried = true;
        hopper.pose.translation.y = 0.65;
        let held = track.advance(hopper, step(true, 0.1));
        assert_eq!(held.pose, hopper.pose);
        assert_eq!(held.foot(MeadowHopper, 2), Transform::IDENTITY);
        hopper.carried = false;
        hopper.pose.translation.y = 0.;
        assert_eq!(track.advance(hopper, step(true, 0.1)).pose, hopper.pose);
    }
}
