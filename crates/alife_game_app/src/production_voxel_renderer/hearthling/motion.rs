//! Playback is local to the renderer. Only committed world poses supply motion.
use super::*;
use crate::production_voxel_renderer::motion_clock::MotionStep;

const WALK: usize = 1;
const RUN: usize = 15;
const CARRY_WALK: usize = 16;
pub(super) const HOLD: usize = 17;

// Full stance travel per cycle, baked by scripts/hearthling_gait.py.
// Walk and Carry walk share contacts but have different clip durations.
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

fn shortest_turn(delta: f32) -> f32 {
    delta.sin().atan2(delta.cos())
}

// Ease into a turn and brake over its last few degrees. Integrate the
// exponential velocity response over the frame, including a reversal.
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
        let target = Pose {
            at: marker.base_translation.xz(),
            body: marker.body_yaw,
            head: marker.head_yaw,
        };
        let scale = (transform.scale.z.abs() * self.stage_scale()).max(f32::EPSILON);
        let motion = &mut self.motion;
        let previous = motion.shown;
        let reset = held || marker.animation == CreatureAnimationState::Sleeping;
        motion.advance(target, step, dt, reset, scale, self.carrying);
        if transform.translation.xz() != motion.shown.at {
            transform.translation.x = motion.shown.at.x;
            transform.translation.z = motion.shown.at.y;
        }
        let rotation = body_rotation(motion.shown.body);
        if transform.rotation != rotation {
            transform.rotation = rotation;
        }
        if let Some(gait) = motion.gait {
            // The radius and stride scale together for a planted pivot.
            let cycles = if motion.pivot {
                let yaw = motion.shown.body - previous.body;
                shortest_turn(yaw).abs() * PIVOT_RADIUS / WALK_STRIDE
            } else {
                let stride = if gait == RUN { RUN_STRIDE } else { WALK_STRIDE };
                let distance = motion.shown.at.distance(previous.at);
                let travel = distance / (stride * scale);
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

    fn advance(
        &mut self,
        target: Pose,
        step: MotionStep,
        dt: f32,
        held: bool,
        scale: f32,
        carrying: bool,
    ) {
        let snap = !self.initialized
            || step.reset
            || held
            || self.held
            || target.at.distance_squared(self.committed.at) > 1.0;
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
        // A heading can change by half a circle in one world observation.
        // Finish the turn even if the next ticks have no movement at all.
        let yaw = shortest_turn(target.body - self.shown.body);
        self.shown.body += turn(yaw, &mut self.turn_speed, TURN_RATE, dt);
        // Head yaw is a bounded offset, not a wrapping compass bearing.
        self.shown.head += turn(
            target.head - self.shown.head,
            &mut self.gaze_speed,
            GAZE_RATE,
            dt,
        );
        if step.changed {
            // A second observation at the same location confirms the stop.
            // Ease out the remaining distance now, even if a worker stall
            // stretched the previous interpolation interval.
            self.from = if target.at == self.committed.at {
                target.at
            } else {
                self.sampled
            };
        }
        self.sampled = self.from.lerp(target.at, step.fraction);
        // Absorb uneven worker intervals without extrapolating. Use the
        // unfiltered endpoints above, so the lag never accumulates per tick.
        let remaining = self.sampled - self.shown.at;
        self.shown.at = if remaining.length_squared() < 1e-8 {
            self.sampled
        } else {
            self.shown.at + remaining * (1. - (-dt / 0.045).exp())
        };
        if step.changed {
            let delta = target.at - self.committed.at;
            self.committed = target;
            let distance = delta.length();
            self.pivot = distance <= 0.001 && yaw.abs() >= 2_f32.to_radians();
            if distance > 0. || self.pivot {
                let elapsed = step.committed_seconds;
                let alpha = 1. - (-elapsed / 0.15).exp();
                self.speed += alpha * (distance / (scale * elapsed) - self.speed);
                self.running = !self.pivot && self.speed >= if self.running { 0.75 } else { 0.90 };
                if !self.pivot {
                    let forward = (body_rotation(target.body) * Vec3::Z).xz();
                    let reverse = delta.dot(forward) < -0.5 * distance;
                    if reverse != self.backing && self.reverse_pending {
                        self.backing = reverse;
                    }
                    self.reverse_pending = reverse != self.backing;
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
            // End of the two-paw lift, with both feet planted and paws at
            // the Carry walk grip. Don't wrap into the start of the lift.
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
            let start = if next == 0 { idle_phase % 3.0 } else { 0.0 };
            player
                .play(desired)
                .repeat()
                .set_weight(0.)
                .set_seek_time(start);
        }
        model.state = next;
        // Use our own pause-aware fade. Both sides of a gait transition
        // sample the same normalized foot phase, including the outgoing clip.
        let mut remaining = 0.;
        for (&node, active) in player.playing_animations_mut() {
            let clip = model.clips.iter().position(|&id| id == node).unwrap();
            if let Some(time) = self.sample(clip) {
                active.set_speed(0.).set_seek_time(time);
            } else {
                active.set_speed(if dt > 0. { 1. } else { 0. });
            }
            if node != desired {
                let weight = (active.weight() - dt / FADE_SECONDS).max(0.);
                active.set_weight(weight);
                remaining += weight;
            }
        }
        for &node in &model.clips {
            if node != desired && player.animation(node).is_some_and(|a| a.weight() == 0.) {
                player.stop(node);
            }
        }
        player
            .play(desired)
            .set_weight((1.0 - remaining).max(0.))
            .seek_time()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker() -> Fvr04ProductionCreatureVisualMarker {
        Fvr04ProductionCreatureVisualMarker {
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
        }
    }

    #[test]
    fn committed_speed_controls_gait_across_worker_gaps_and_life_stages() {
        for stage in stage_art().stages.keys() {
            for fps in [30, 60, 120] {
                let mut visual = HearthlingVisual::new(Default::default());
                visual.stage = stage.as_str();
                let mut marker = marker();
                let mut root = Transform::from_scale(Vec3::splat(1.25));
                let scale = visual.stage_scale();
                assert!((visual.contact_radius(&root) - 0.25 * scale).abs() < 1e-6);
                let mut clock = motion_clock::MotionClock::default();
                let dt = 1. / fps as f32;
                visual.present(&marker, &mut root, clock.advance(1, dt, false), dt, false);
                let mut tick = 1;
                for (speed, gait) in [(0.8, WALK), (2., RUN), (0.6, CARRY_WALK)] {
                    visual.carrying = gait == CARRY_WALK;
                    for n in 0..12 {
                        let advance = 1 + n % 2;
                        tick += advance;
                        marker.base_translation.x += speed * scale * advance as f32 / 20.;
                        for frame in 0..(fps / 10 + (n as i32 % 3 - 1) * fps / 30) {
                            let step = clock.advance(tick, dt, false);
                            let before = root.translation.x;
                            let phase = visual.motion.phase;
                            visual.present(&marker, &mut root, step, dt, false);
                            if gait != RUN || n >= 1 {
                                assert_eq!(
                                    visual.motion.gait,
                                    Some(gait),
                                    "{stage} {fps} {n} {frame}"
                                );
                            }
                            let stride = if visual.motion.running && !visual.carrying {
                                RUN_STRIDE
                            } else {
                                WALK_STRIDE
                            };
                            let expected = (phase
                                + (root.translation.x - before) / (stride * scale * 1.25))
                                .rem_euclid(1.);
                            assert!((visual.motion.phase - expected).abs() < 1e-5);
                        }
                    }
                }
                for _ in 0..fps {
                    let step = clock.advance(tick, dt, false);
                    let phase = visual.motion.phase;
                    let at = root.translation;
                    visual.present(&marker, &mut root, step, dt, false);
                    if at == root.translation {
                        assert_eq!(phase, visual.motion.phase);
                    }
                    assert_eq!(visual.motion.gait.is_none(), step.stalled);
                }
                assert_eq!(visual.motion.gait, None);
                marker.base_translation.x += 0.02;
                visual.present(
                    &marker,
                    &mut root,
                    clock.advance(tick + 1, dt, false),
                    dt,
                    false,
                );
                assert!(visual.motion.gait.is_some());
                visual.present(
                    &marker,
                    &mut root,
                    clock.advance(tick + 2, dt, false),
                    dt,
                    false,
                );
                // A single blocked tick should not flicker back to idle
                // while the displayed pose is still catching up.
                for _ in 0..fps / 2 {
                    visual.present(
                        &marker,
                        &mut root,
                        clock.advance(tick + 2, dt, false),
                        dt,
                        false,
                    );
                }
                assert_eq!(visual.motion.gait, None);
                assert_eq!(root.translation.x, marker.base_translation.x);
            }
        }
    }

    #[test]
    fn pivots_step_once_and_backing_needs_two_committed_observations() {
        let mut visual = HearthlingVisual::new(Default::default());
        let mut root = Transform::from_scale(Vec3::splat(1.25));
        let mut marker = marker();
        let mut clock = motion_clock::MotionClock::default();
        let dt = 0.025;
        for _ in 0..2 {
            visual.present(&marker, &mut root, clock.advance(1, dt, false), dt, false);
        }
        for tick in 2..=3 {
            visual.carrying = tick == 3;
            marker.base_translation.x += 0.0005;
            marker.body_yaw += 20_f32.to_radians();
            for _ in 0..2 {
                visual.present(
                    &marker,
                    &mut root,
                    clock.advance(tick, dt, false),
                    dt,
                    false,
                );
                assert_eq!(
                    visual.motion.gait,
                    Some(if visual.carrying { CARRY_WALK } else { WALK })
                );
                assert!(
                    (visual.motion.phase - visual.motion.shown.body * PIVOT_RADIUS / WALK_STRIDE)
                        .abs()
                        < 1e-5
                );
            }
        }
        for tick in 4..=7 {
            marker.base_translation.x += if tick < 6 { -0.02 } else { 0.02 };
            for _ in 0..2 {
                visual.present(
                    &marker,
                    &mut root,
                    clock.advance(tick, dt, false),
                    dt,
                    false,
                );
                assert_eq!(visual.motion.backing, matches!(tick, 5 | 6));
            }
        }
        marker.animation = CreatureAnimationState::Sleeping;
        let phase = visual.motion.phase;
        marker.body_yaw += 0.4;
        visual.present(&marker, &mut root, clock.advance(8, dt, false), dt, false);
        assert_eq!(phase, visual.motion.phase);
        assert_eq!(visual.motion.gait, None);
    }

    #[test]
    fn gaze_wrap_pause_and_release_keep_pose_without_phantom_steps() {
        let mut visual = HearthlingVisual::new(Default::default());
        let mut root = Transform::default();
        let mut marker = marker();
        marker.body_yaw = 3.;
        let mut clock = motion_clock::MotionClock::default();
        for _ in 0..2 {
            visual.present(
                &marker,
                &mut root,
                clock.advance(1, 0.05, false),
                0.05,
                false,
            );
        }
        marker.body_yaw = -3.;
        marker.head_yaw = 0.6;
        marker.base_translation.x = 0.1;
        visual.present(
            &marker,
            &mut root,
            clock.advance(2, 0.05, false),
            0.05,
            false,
        );
        assert!((3.0..3.14).contains(&visual.motion.shown.body));
        assert!((0.0..0.3).contains(&visual.motion.head_yaw()));
        assert!(
            !visual.motion.backing,
            "one observation cannot reverse the cycle"
        );
        let phase = visual.motion.phase;
        let midway = root;
        visual.present(&marker, &mut root, clock.advance(2, 1., true), 0., false);
        assert_eq!(root, midway);
        for (held, x) in [(true, 3.), (true, 3.1), (false, 3.15), (false, -42.)] {
            marker.base_translation.x = x;
            visual.present(
                &marker,
                &mut root,
                clock.advance(2, 0.01, false),
                0.01,
                held,
            );
            assert_eq!(root.translation.x, x);
            assert_eq!(visual.motion.phase, phase);
            assert_eq!(visual.motion.gait, None);
        }
    }

    #[test]
    fn half_turn_eases_in_finishes_on_idle_ticks_and_never_spins_in_place() {
        for fps in [30, 60, 120] {
            let mut visual = HearthlingVisual::new(Default::default());
            let mut root = Transform::default();
            let mut marker = marker();
            let mut clock = motion_clock::MotionClock::default();
            let dt = 1. / fps as f32;
            visual.present(&marker, &mut root, clock.advance(1, dt, false), dt, false);
            marker.body_yaw = 3.1;
            marker.head_yaw = -0.8;
            for frame in 0..fps * 2 {
                let before = visual.motion.shown;
                let step = clock.advance(2 + frame * 20 / fps, dt, false);
                visual.present(&marker, &mut root, step, dt, false);
                let travel = visual.motion.shown.body - before.body;
                assert!((0.0..=TURN_RATE * dt + 1e-6).contains(&travel));
                assert!((visual.motion.shown.head - before.head).abs() <= GAZE_RATE * dt + 1e-6);
                if frame == 0 {
                    assert!(travel < 0.5 * TURN_RATE * dt);
                }
                if frame == fps / 2 {
                    assert!((1.2..1.4).contains(&visual.motion.shown.body));
                    assert_eq!(visual.motion.gait, Some(WALK));
                }
                assert_eq!(root.translation, Vec3::ZERO);
            }
            assert!((visual.motion.shown.body - marker.body_yaw).abs() < 1e-5);
            assert_eq!(visual.motion.shown.head, marker.head_yaw);
            assert_eq!(visual.motion.gait, None);
        }
    }

    #[test]
    fn reversing_a_fade_keeps_weights_normalized_and_gait_seek_locked() {
        let (_, clips) = AnimationGraph::from_clips(CLIP_NAMES.map(|_| Handle::default()));
        let mut model = HearthlingPlayer {
            root: Entity::PLACEHOLDER,
            clips,
            state: WALK,
        };
        let mut player = AnimationPlayer::default();
        player.play(model.clips[WALK]).repeat();
        let motion = Locomotion {
            phase: 0.25,
            ..default()
        };
        for (next, dt, weight) in [(RUN, 0.06, 0.5), (RUN, 0., 0.5), (WALK, 0.03, 0.75)] {
            motion.play(&mut player, &mut model, next, dt, 0.);
            for (clip, frames) in [(WALK, 28.), (RUN, 18.)] {
                let active = player.animation(model.clips[clip]).unwrap();
                assert_eq!(active.speed(), 0.);
                assert!((active.seek_time() - 0.25 * frames / 24.).abs() < 1e-6);
                let expected = if clip == next { weight } else { 1. - weight };
                assert!((active.weight() - expected).abs() < 1e-6);
            }
        }
        motion.play(&mut player, &mut model, HOLD, FADE_SECONDS, 0.);
        assert_eq!(player.playing_animations().count(), 1);
        assert_eq!(
            player.animation(model.clips[HOLD]).unwrap().seek_time(),
            2.75
        );
    }
}
