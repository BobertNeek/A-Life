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
        let current = Sample { pose: target.pose, swim: target.swim, leap: target.leap, ..default() };
        Self { start: current, current, carried: target.carried }
    }

    pub(super) fn advance(&mut self, target: Target, step: MotionStep) -> Sample {
        if step.changed {
            self.start = self.current;
        }
        let start = self.start;
        let delta = target.pose.translation - start.pose.translation;
        if step.reset || target.carried || self.carried || delta.length_squared() > 1.0 {
            *self = Self::new(target);
            return self.current;
        }
        let (t, distance) = (step.fraction, delta.xz().length());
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
        let previous = self.current.pose.rotation;
        let angle = previous.angle_between(pose.rotation);
        if step.frame_seconds == 0. {
            pose.rotation = previous;
        } else if angle > 0.001 {
            let travel = (3.1 * step.frame_seconds).min(angle * (1. - (-step.frame_seconds / 0.065).exp()));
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
            sample.leap = (sample.phase * std::f32::consts::PI).sin() * sample.weight;
            sample.pose.translation.y += sample.leap * 0.16;
        }
        sample
    }
}

pub(super) fn stride(kind: WildlifeKind) -> f32 {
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
            return Transform::from_xyz(if front { -0.012 } else { 0.027 } * self.leap, 0.01 * self.leap, 0.);
        }
        let phase = (self.phase + if front == leg.is_multiple_of(2) { 0.5 } else { 0. }).fract();
        let (reach, lift) = if phase < 0.5 {
            (0.25 - phase, 0.)
        } else {
            let s = (phase - 0.5) * 2.;
            let arc = 4. * s * (1. - s);
            (s * s * (3. - 2. * s) - 0.5 * s - 0.25, arc * arc * 0.105)
        };
        let forward = if kind == TideCrab { Vec3::Z } else { Vec3::NEG_X };
        let mut offset = (forward * reach + Vec3::Y * lift) * (stride(kind) * self.weight);
        if kind == PondFrog {
            offset = offset.lerp(Vec3::X * if front { -0.018 } else { 0.043 }, self.leap);
        }
        Transform::from_translation(offset)
    }
}

#[cfg(test)]
#[test]
fn wildlife_gait_cancels_travel_turns_short_way_and_bounds_hopper_carry() {
    let target = |kind| Target { tick: 1, kind, pose: Transform::IDENTITY, swim: 0., leap: 0., carried: false };
    let step = |changed, fraction| MotionStep {
        frame_seconds: 1. / 60.,
        changed,
        reset: false,
        fraction,
        tick: fraction,
        committed_seconds: 0.05,
        stalled: false,
    };
    for kind in [BristleBoar, RiverOtter, MeadowBunny, MossTortoise, PondFrog, TideCrab, DewBeetle] {
        let mut obs = target(kind);
        let mut track = Track::new(obs);
        let fwd = if kind == TideCrab { Vec3::Z } else { Vec3::NEG_X };
        obs.pose.translation = fwd * stride(kind) * 0.1;
        let a = track.advance(obs, step(true, 1.));
        obs.pose.translation *= 3.;
        let b = track.advance(obs, step(true, 1.));
        let foot = |s: Sample, leg| s.pose.translation + s.foot(kind, leg).translation;
        for leg in [1, 2] {
            assert!(foot(a, leg).distance(foot(b, leg)) < 1e-6 && foot(b, leg).y == 0.);
        }
        assert!(foot(b, 0).y > 0. && foot(b, 3).y > 0.);
        let still = track.advance(obs, step(true, 1.));
        for leg in 0..4 {
            assert_eq!(still.foot(kind, leg), Transform::IDENTITY);
        }
    }
    let mut bird = target(CoastalGull);
    bird.pose.rotation = Quat::from_rotation_y(3.);
    let mut track = Track::new(bird);
    bird.pose.rotation = Quat::from_rotation_y(-3.);
    bird.pose.translation.x = 0.2;
    let half = track.advance(bird, step(true, 0.5));
    let travel = half.pose.rotation.angle_between(Quat::from_rotation_y(3.));
    assert!(
        travel > 0.
            && travel < 0.053
            && (half.pose.rotation * Vec3::X).distance(Vec3::NEG_X) < 0.14
            && half.pose.translation.x == 0.1
    );
    assert_eq!(track.advance(bird, MotionStep { frame_seconds: 0., ..step(false, 0.5) }).pose, half.pose);
    for _ in 0..60 {
        track.advance(bird, step(false, 1.));
    }
    assert_eq!(track.current.pose, bird.pose);

    let mut hopper = target(MeadowHopper);
    let mut track = Track::new(hopper);
    hopper.pose.translation.x = 0.24;
    assert!(track.advance(hopper, step(true, 1.)).pose.translation.y > 0.15);
    hopper.pose.translation.x = 0.48;
    assert_eq!(track.advance(hopper, step(true, 1.)).pose, hopper.pose);
    hopper.carried = true;
    hopper.pose.translation.y = 0.65;
    let held = track.advance(hopper, step(true, 0.1));
    assert!(held.pose == hopper.pose && held.foot(MeadowHopper, 2) == Transform::IDENTITY);
    hopper.carried = false;
    hopper.pose.translation.y = 0.;
    assert_eq!(track.advance(hopper, step(true, 0.1)).pose, hopper.pose);
}
