//! Playback is local to the renderer. Only committed world poses supply motion.
use super::*;
use crate::production_voxel_renderer::motion_clock::MotionStep;

const WALK: usize = 1;
const RUN: usize = 15;
const CARRY_WALK: usize = 16;
pub(super) const HOLD: usize = 17;

// Stance travel extrapolated over one full cycle of the exported Foot tracks.
// Walk and Carry walk share contacts but have different clip durations.
const WALK_STRIDE: f32 = 0.2467;
const RUN_STRIDE: f32 = 0.618;
const FADE_SECONDS: f32 = 0.12;

#[derive(Clone, Copy, Default)]
struct Pose {
    at: Vec2,
    body: f32,
    head: f32,
}

impl Pose {
    fn interpolate(self, target: Self, t: f32) -> Self {
        if t >= 1.0 {
            return target;
        }
        let turn = target.body - self.body;
        Self {
            at: self.at + (target.at - self.at) * t,
            body: self.body + turn.sin().atan2(turn.cos()) * t,
            // Head yaw is a limited offset, never a wrapping compass bearing.
            head: self.head + (target.head - self.head) * t,
        }
    }
}

#[derive(Default)]
pub(super) struct Locomotion {
    from: Pose,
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
        let motion = &mut self.motion;
        let delta = motion.advance(target, step, dt, held);
        if transform.translation.xz() != motion.shown.at {
            transform.translation.x = motion.shown.at.x;
            transform.translation.z = motion.shown.at.y;
        }
        let rotation = body_rotation(motion.shown.body);
        if transform.rotation != rotation {
            transform.rotation = rotation;
        }
        if delta != Vec2::ZERO {
            let scale =
                (transform.scale.z.abs() * stage_art().stages[self.stage].scale).max(f32::EPSILON);
            // Select once per observation. The last partial frame can be
            // shorter than a normal step when rendering at a variable rate.
            if step.changed {
                motion.running =
                    delta.length() / (dt * scale) > if motion.running { 0.42 } else { 0.58 };
            }
            let gait = if self.carrying {
                CARRY_WALK
            } else if motion.running {
                RUN
            } else {
                WALK
            };
            motion.gait = Some(gait);
            let stride = if gait == RUN { RUN_STRIDE } else { WALK_STRIDE };
            // A backing animal keeps its own heading. Reverse the cycle when
            // its planted foot needs to travel forward relative to the body.
            let reverse = delta.dot((rotation * Vec3::Z).xz()) < -0.5 * delta.length();
            let travel = delta.length() / (stride * scale);
            motion.phase = (motion.phase + if reverse { -travel } else { travel }).rem_euclid(1.);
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

    fn advance(&mut self, target: Pose, step: MotionStep, dt: f32, held: bool) -> Vec2 {
        let previous = self.shown;
        // A drag, drop, restore or relocation is not a stride. Rebase both
        // ends so the first frame after release cannot walk back to the hand.
        let snap = !self.initialized
            || step.reset
            || held
            || self.held
            || target.at.distance_squared(previous.at) > 1.0;
        self.initialized = true;
        self.held = held;
        if snap {
            self.from = target;
            self.shown = target;
            self.gait = None;
            self.running = false;
            return Vec2::ZERO;
        }
        if dt <= 0.0 {
            return Vec2::ZERO;
        }
        if step.changed {
            self.from = previous;
        }
        self.shown = self.from.interpolate(target, step.fraction);
        self.gait = None;
        self.shown.at - previous.at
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
    fn steps_follow_rendered_travel_at_every_age_and_settle_when_blocked() {
        for stage in stage_art().stages.keys() {
            let mut visual = HearthlingVisual::new(Default::default());
            visual.stage = stage.as_str();
            let mut marker = marker();
            let mut root = Transform::from_scale(Vec3::splat(1.25));
            let scale = root.scale.z * stage_art().stages[visual.stage].scale;
            let mut clock = motion_clock::MotionClock::default();
            let dt = 1. / 60.;
            for frame in 0..6 {
                visual.present(&marker, &mut root, clock.advance(1, dt, false), dt, false);
                assert_eq!(visual.motion.gait, None, "blocked frame {frame}");
            }
            for (tick, gait, stride) in [
                (2, WALK, WALK_STRIDE),
                (3, RUN, RUN_STRIDE),
                (4, CARRY_WALK, WALK_STRIDE),
            ] {
                visual.carrying = gait == CARRY_WALK;
                let start = root.translation.x;
                let phase = visual.motion.phase;
                marker.base_translation.x += stride * scale * 0.125;
                for frame in 1..=6 {
                    let step = clock.advance(tick, dt, false);
                    visual.present(&marker, &mut root, step, dt, false);
                    let cycles = 0.125 * frame as f32 / 6.;
                    assert_eq!(visual.motion.gait, Some(gait));
                    assert!((root.translation.x - start - stride * scale * cycles).abs() < 1e-5);
                    assert!((visual.motion.phase - phase - cycles).abs() < 1e-5);
                }
            }
            let phase = visual.motion.phase;
            visual.present(&marker, &mut root, clock.advance(5, dt, false), dt, false);
            assert_eq!(visual.motion.gait, None);
            assert_eq!(visual.motion.phase, phase);
        }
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
        assert!((root.rotation * Vec3::Z).abs_diff_eq(Vec3::NEG_X, 1e-5));
        assert!((visual.motion.head_yaw() - 0.3).abs() < 1e-5);
        assert!(visual.motion.phase > 0.9, "backing up reverses the cycle");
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
