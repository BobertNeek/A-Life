//! Playback is local to the renderer. Only committed world poses supply motion.
use super::*;
use crate::production_voxel_renderer::motion_clock::MotionStep;

const WALK: usize = 1;
const RUN: usize = 15;
const CARRY_WALK: usize = 16;
const WALK_STRIDE: f32 = 0.36;
const RUN_STRIDE: f32 = 0.704;
const PIVOT_RADIUS: f32 = 0.136;
const TURN_RATE: f32 = 2.7;
const GAZE_RATE: f32 = 4.5;

#[derive(Clone, Copy, Default)]
struct Pose {
    at: Vec2,
    body: f32,
    head: f32,
}
fn shortest_turn(d: f32) -> f32 {
    d.sin().atan2(d.cos())
}
fn turn(error: f32, velocity: &mut f32, limit: f32, dt: f32) -> f32 {
    const RESPONSE: f32 = 0.04;
    let desired = (error * 10.).clamp(-limit, limit);
    let change = (desired - *velocity) * (1. - (-dt / RESPONSE).exp());
    let travel = desired * dt - change * RESPONSE;
    if error.abs() < 0.0001 || (travel.signum() == error.signum() && travel.abs() >= error.abs()) {
        *velocity = 0.;
        error
    } else {
        *velocity += change;
        travel
    }
}

#[derive(Default)]
pub(super) struct Locomotion {
    committed: Pose,
    speed: f32,
    backing: bool,
    reverse_pending: bool,
    pivot: bool,
    from: Vec2,
    sampled: Vec2,
    turn_speed: f32,
    gaze_speed: f32,
    // Two response times turn changes in speed into a short lean and recovery.
    drive: f32,
    balance: f32,
    eyes: f32,
    shown: Pose,
    phase: f32,
    running: bool,
    held: bool,
    initialized: bool,
    pub(super) gait: Option<usize>,
    // Measured on the selected form after fitting it to the actor. A saved
    // walk uses the same support distance at both walking and running speed.
    pub(super) authored_stride: Option<f32>,
}

impl HearthlingVisual {
    pub(super) fn present(
        &mut self,
        marker: &CreatureVisualMarker,
        transform: &mut Transform,
        step: MotionStep,
        dt: f32,
        held: bool,
    ) {
        let target = Pose { at: marker.base_translation.xz(), body: marker.body_yaw, head: marker.head_yaw };
        let scale = (transform.scale.z.abs() * self.stage_scale()).max(f32::EPSILON);
        let prev = self.motion.shown;
        let motion = &mut self.motion;
        motion.advance(
            target,
            step,
            dt,
            held || marker.animation == CreatureAnimationState::Sleeping,
            scale,
            self.carrying,
        );
        if !motion.held && dt > 0. && !step.reset {
            let speed = if motion.pivot { 0. } else { motion.speed.min(1.6) };
            let signed = if motion.backing { -speed } else { speed };
            motion.drive += (signed - motion.drive) * (1. - (-dt * 18.).exp());
            motion.balance += (motion.drive - motion.balance) * (1. - (-dt * 5.).exp());
        }
        if transform.translation.xz() != motion.shown.at {
            transform.translation.x = motion.shown.at.x;
            transform.translation.z = motion.shown.at.y;
        }
        let rot = body_rotation(motion.shown.body);
        if transform.rotation != rot {
            transform.rotation = rot;
        }
        if let Some(gait) = motion.gait {
            let cycles = if motion.pivot {
                shortest_turn(motion.shown.body - prev.body).abs() * PIVOT_RADIUS / WALK_STRIDE
            } else {
                let stride = motion.authored_stride.map_or_else(
                    || (if gait == RUN { RUN_STRIDE } else { WALK_STRIDE }) * scale,
                    |metres| (metres * transform.scale.z.abs()).max(f32::EPSILON),
                );
                let travel = motion.shown.at.distance(prev.at) / stride;
                if motion.backing {
                    -travel
                } else {
                    travel
                }
            };
            motion.phase = (motion.phase + cycles).rem_euclid(1.);
        }
    }
}

impl Locomotion {
    pub(super) fn gaze(&self) -> f32 {
        -self.eyes.clamp(-1., 1.)
    }
    pub(super) fn glance(&self) -> f32 {
        -self.shown.head.clamp(-1., 1.)
    }
    pub(super) fn weight_shift(&self) -> Quat {
        let bank = (self.turn_speed * 0.026 * self.drive.abs()).clamp(-0.075, 0.075);
        let lean = (0.036 * self.drive + 0.10 * (self.drive - self.balance)).clamp(-0.11, 0.11);
        Quat::from_euler(EulerRot::YXZ, 0., lean, bank)
    }
    pub(super) fn stride_phase(&self) -> f32 {
        self.phase
    }
    fn stop(&mut self) {
        self.gait = None;
        self.speed = 0.;
        self.running = false;
        self.backing = false;
        self.reverse_pending = false;
        self.pivot = false;
    }

    fn advance(&mut self, target: Pose, step: MotionStep, dt: f32, held: bool, scale: f32, carrying: bool) {
        let snap =
            !self.initialized || step.reset || held || self.held || target.at.distance_squared(self.committed.at) > 1.0;
        self.initialized = true;
        self.held = held;
        if snap {
            self.from = target.at;
            self.sampled = target.at;
            self.turn_speed = 0.;
            self.gaze_speed = 0.;
            self.drive = 0.;
            self.balance = 0.;
            self.eyes = target.head;
            self.shown = target;
            self.committed = target;
            self.stop();
            return;
        }
        if dt <= 0.0 {
            return;
        }
        let yaw = shortest_turn(target.body - self.shown.body);
        self.shown.body += turn(yaw, &mut self.turn_speed, TURN_RATE, dt);
        // A committed turn tells us where to look while the torso catches up.
        // Use the same world-to-model yaw convention as body_rotation.
        let aim = (target.head + yaw.clamp(-0.84, 0.84)).clamp(-1., 1.);
        self.eyes += (aim - self.eyes) * (1. - (-dt * 36.).exp());
        self.shown.head += turn(aim - self.shown.head, &mut self.gaze_speed, GAZE_RATE, dt);
        if step.changed {
            self.from = if target.at == self.committed.at { target.at } else { self.sampled };
        }
        self.sampled = self.from.lerp(target.at, step.fraction);
        let rem = self.sampled - self.shown.at;
        self.shown.at = if rem.length_squared() < (0.003 * scale).powi(2) {
            self.sampled
        } else {
            let settle = if self.from == target.at || step.stalled { 0.026 } else { 0.045 };
            self.shown.at + rem * (1. - (-dt / settle).exp())
        };
        if step.changed {
            let delta = target.at - self.committed.at;
            self.committed = target;
            let dist = delta.length();
            self.pivot = dist <= 0.001 && yaw.abs() >= 2_f32.to_radians();
            if dist > 0. || self.pivot {
                let e = step.committed_seconds;
                self.speed += (1. - (-e / 0.15).exp()) * (dist / (scale * e) - self.speed);
                self.running = !self.pivot && self.speed >= if self.running { 0.75 } else { 0.90 };
                if !self.pivot {
                    let rev = delta.dot((body_rotation(target.body) * Vec3::Z).xz()) < -0.5 * dist;
                    if rev != self.backing && self.reverse_pending {
                        self.backing = rev;
                    }
                    self.reverse_pending = rev != self.backing;
                } else {
                    self.reverse_pending = false;
                }
                self.gait = Some(if carrying {
                    CARRY_WALK
                } else if self.running {
                    RUN
                } else {
                    WALK
                });
            }
        }
        if self.pivot {
            if yaw.abs() < 0.5_f32.to_radians() {
                self.stop();
            }
        } else if step.stalled || (self.shown.at == target.at && self.from == target.at) {
            self.stop();
        }
    }
}

#[cfg(test)]
#[test]
fn eyes_lead_head_into_a_committed_turn_then_recenter() {
    let mut motion = Locomotion::default();
    let mut clock = crate::production_voxel_renderer::motion_clock::MotionClock::default();
    let dt = 1. / 60.;
    motion.advance(Pose::default(), clock.advance(0, dt, false), dt, false, 1., false);
    let left = Pose { body: 0.8, ..Pose::default() };
    motion.advance(left, clock.advance(1, dt, false), dt, false, 1., false);
    assert!(motion.gaze() < motion.glance() && motion.glance() < 0.);
    for _ in 0..100 {
        motion.advance(left, clock.advance(1, dt, false), dt, false, 1., false);
    }
    assert!(motion.gaze().abs() < 0.001 && motion.glance().abs() < 0.001);
}
