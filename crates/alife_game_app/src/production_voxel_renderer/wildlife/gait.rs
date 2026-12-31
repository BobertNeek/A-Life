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
