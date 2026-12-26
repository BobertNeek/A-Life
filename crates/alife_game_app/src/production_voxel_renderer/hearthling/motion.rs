//! Playback is local to the renderer. Only committed world poses supply motion.
use super::*;
use crate::production_voxel_renderer::motion_clock::MotionStep;

const WALK: usize = 1;
const RUN: usize = 15;
const CARRY_WALK: usize = 16;
pub(super) const HOLD: usize = 17;
const WALK_STRIDE: f32 = 0.36;
const RUN_STRIDE: f32 = 0.704;
const PIVOT_RADIUS: f32 = 0.136;
const FADE_SECONDS: f32 = 0.12;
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
        marker: &Fvr04ProductionCreatureVisualMarker,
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
    pub(super) fn head_yaw(&self) -> f32 {
        self.shown.head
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
        self.shown.head += turn(target.head - self.shown.head, &mut self.gaze_speed, GAZE_RATE, dt);
        if step.changed {
            self.from = if target.at == self.committed.at { target.at } else { self.sampled };
        }
        self.sampled = self.from.lerp(target.at, step.fraction);
        let rem = self.sampled - self.shown.at;
        self.shown.at =
            if rem.length_squared() < 1e-8 { self.sampled } else { self.shown.at + rem * (1. - (-dt / 0.045).exp()) };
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

    fn sample(&self, clip: usize) -> Option<f32> {
        let frames = match clip {
            WALK => 28.,
            RUN => 18.,
            CARRY_WALK => 34.,
            HOLD => return Some(66. / 24.),
            _ => return None,
        };
        Some(self.phase * frames / 24.)
    }

    pub(super) fn play(
        &self,
        player: &mut AnimationPlayer,
        model: &mut HearthlingPlayer,
        next: usize,
        dt: f32,
        idle_phase: f32,
    ) -> f32 {
        let desired = model.clips[next];
        if !player.is_playing_animation(desired) {
            player.play(desired).repeat().set_weight(0.).set_seek_time(if next == 0 { idle_phase % 3.0 } else { 0.0 });
        }
        model.state = next;
        let mut remaining = 0.;
        for (&node, active) in player.playing_animations_mut() {
            let clip = model.clips.iter().position(|&id| id == node).unwrap();
            if let Some(t) = self.sample(clip) {
                active.set_speed(0.).set_seek_time(t);
            } else {
                active.set_speed(if dt > 0. { 1. } else { 0. });
            }
            if node != desired {
                let w = (active.weight() - dt / FADE_SECONDS).max(0.);
                active.set_weight(w);
                remaining += w;
            }
        }
        for &node in &model.clips {
            if node != desired && player.animation(node).is_some_and(|a| a.weight() == 0.) {
                player.stop(node);
            }
        }
        player.play(desired).set_weight((1.0 - remaining).max(0.)).seek_time()
    }
}

#[cfg(test)]
#[test]
fn locomotion_gait_pivots_backing_turns_and_fade_lock_work() {
    let mk = || Fvr04ProductionCreatureVisualMarker {
        stable_id: WorldEntityId(1),
        organism_id: OrganismId(1),
        tile: VoxelTileCoord::new(0, 0),
        expression: CreatureExpressionState::Neutral,
        animation: CreatureAnimationState::Moving,
        lod: Fvr04CreatureLod::CompactVoxel,
        base_translation: Vec3::ZERO,
        local_offset: Vec3::ZERO,
        base_scale: Vec3::ONE,
        local_bounds: LOCAL_BOUNDS,
        surface_height: 0.,
        body_yaw: 0.,
        head_yaw: 0.,
        phase: 0.,
    };
    // An assigned walk is already measured in this form's model metres.
    // Changing speed must not substitute the default run length halfway.
    {
        let mut v = HearthlingVisual::new(default());
        let mut m = mk();
        let mut r = Transform::from_scale(Vec3::splat(1.25));
        let mut c = motion_clock::MotionClock::default();
        v.motion.authored_stride = Some(0.28);
        v.stage = "Baby";
        let dt = 1. / 60.;
        v.present(&m, &mut r, c.advance(1, dt, false), dt, false);
        for tick in 2..=21 {
            m.base_translation.x += if tick > 10 { 0.1 } else { 0.025 };
            for _ in 0..3 {
                let (x, start) = (r.translation.x, v.motion.phase);
                v.present(&m, &mut r, c.advance(tick, dt, false), dt, false);
                let expected = (start + (r.translation.x - x) / (0.28 * 1.25)).rem_euclid(1.);
                assert!((v.motion.phase - expected).abs() < 1e-5);
            }
        }
        assert!(r.translation.x > 0.5 && v.motion.running);
    }
    for stage in stage_art().stages.keys() {
        for fps in [30, 60, 120] {
            let (mut v, mut m, mut r, mut c, dt) = (
                HearthlingVisual::new(default()),
                mk(),
                Transform::from_scale(Vec3::splat(1.25)),
                motion_clock::MotionClock::default(),
                1. / fps as f32,
            );
            v.stage = stage.as_str();
            let scale = v.stage_scale();
            assert!((v.contact_radius(&r) - 0.25 * scale).abs() < 1e-6);
            v.present(&m, &mut r, c.advance(1, dt, false), dt, false);
            let mut tick = 1;
            for (speed, gait) in [(0.8, WALK), (2., RUN), (0.6, CARRY_WALK)] {
                v.carrying = gait == CARRY_WALK;
                for n in 0..12 {
                    let adv = 1 + n % 2;
                    tick += adv;
                    m.base_translation.x += speed * scale * adv as f32 / 20.;
                    for _ in 0..(fps / 10 + (n as i32 % 3 - 1) * fps / 30) {
                        let (bx, ph) = (r.translation.x, v.motion.phase);
                        v.present(&m, &mut r, c.advance(tick, dt, false), dt, false);
                        if gait != RUN || n >= 1 {
                            assert_eq!(v.motion.gait, Some(gait));
                        }
                        let st = if v.motion.running && !v.carrying { RUN_STRIDE } else { WALK_STRIDE };
                        assert!(
                            (v.motion.phase - (ph + (r.translation.x - bx) / (st * scale * 1.25)).rem_euclid(1.)).abs()
                                < 1e-5
                        );
                    }
                }
            }
            for _ in 0..fps {
                let s = c.advance(tick, dt, false);
                let (ph, at) = (v.motion.phase, r.translation);
                v.present(&m, &mut r, s, dt, false);
                if at == r.translation {
                    assert_eq!(ph, v.motion.phase);
                }
                assert_eq!(v.motion.gait.is_none(), s.stalled);
            }
        }
    }
    let (mut v, mut r, mut m, mut c, dt) = (
        HearthlingVisual::new(default()),
        Transform::from_scale(Vec3::splat(1.25)),
        mk(),
        motion_clock::MotionClock::default(),
        0.025,
    );
    for _ in 0..2 {
        v.present(&m, &mut r, c.advance(1, dt, false), dt, false);
    }
    for tick in 2..=3 {
        v.carrying = tick == 3;
        m.base_translation.x += 0.0005;
        m.body_yaw += 20_f32.to_radians();
        for _ in 0..2 {
            v.present(&m, &mut r, c.advance(tick, dt, false), dt, false);
            assert_eq!(v.motion.gait, Some(if v.carrying { CARRY_WALK } else { WALK }));
            assert!((v.motion.phase - v.motion.shown.body * PIVOT_RADIUS / WALK_STRIDE).abs() < 1e-5);
        }
    }
    for tick in 4..=7 {
        m.base_translation.x += if tick < 6 { -0.02 } else { 0.02 };
        for _ in 0..2 {
            v.present(&m, &mut r, c.advance(tick, dt, false), dt, false);
            assert_eq!(v.motion.backing, matches!(tick, 5 | 6));
        }
    }
    let ph = v.motion.phase;
    m.animation = CreatureAnimationState::Sleeping;
    m.body_yaw += 0.4;
    v.present(&m, &mut r, c.advance(8, dt, false), dt, false);
    assert!(v.motion.phase == ph && v.motion.gait.is_none());

    let (_, clips) = AnimationGraph::from_clips(CLIP_NAMES.map(|_| Handle::default()));
    let (mut model, mut player, motion) = (
        HearthlingPlayer { root: Entity::PLACEHOLDER, clips, state: WALK },
        AnimationPlayer::default(),
        Locomotion { phase: 0.25, ..default() },
    );
    player.play(model.clips[WALK]).repeat();
    for (next, dt, w) in [(RUN, 0.06, 0.5), (RUN, 0., 0.5), (WALK, 0.03, 0.75)] {
        motion.play(&mut player, &mut model, next, dt, 0.);
        for (clip, f) in [(WALK, 28.), (RUN, 18.)] {
            let a = player.animation(model.clips[clip]).unwrap();
            assert!(
                a.speed() == 0.
                    && (a.seek_time() - 0.25 * f / 24.).abs() < 1e-6
                    && (a.weight() - if clip == next { w } else { 1. - w }).abs() < 1e-6
            );
        }
    }
    motion.play(&mut player, &mut model, HOLD, FADE_SECONDS, 0.);
    assert!(
        player.playing_animations().count() == 1 && player.animation(model.clips[HOLD]).unwrap().seek_time() == 2.75
    );
}
