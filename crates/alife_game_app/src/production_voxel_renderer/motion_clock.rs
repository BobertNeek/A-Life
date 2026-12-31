//! Present completed intervals at the rate they arrive. A desktop frame can
//! render while the simulation worker owns the world, or publish several ticks.

#[derive(Default)]
pub(super) struct MotionClock {
    last: Option<u64>,
    since_commit: f32,
    duration: f32,
    elapsed: f32,
    from_tick: f32,
}

#[derive(Clone, Copy)]
pub(super) struct MotionStep {
    #[cfg(feature = "gpu-runtime")]
    pub frame_seconds: f32,
    pub changed: bool,
    pub reset: bool,
    pub fraction: f32,
    pub tick: f32,
    pub committed_seconds: f32,
    pub stalled: bool,
}

impl MotionClock {
    pub(super) fn advance(&mut self, tick: u64, dt: f32, paused: bool) -> MotionStep {
        let dt = if paused { 0.0 } else { dt };
        self.since_commit += dt;
        let changed = self.last != Some(tick);
        // A load, single step while paused, or a discontinuity is a new pose.
        // Never play a journey across snapshots we didn't observe.
        let reset = changed
            && (paused
                || self
                    .last
                    .is_none_or(|last| tick < last || tick - last > u64::from(alife_world::WORLD_TICKS_PER_SECOND)));
        let committed_seconds = if changed && !reset {
            (tick - self.last.unwrap()) as f32 / alife_world::WORLD_TICKS_PER_SECOND as f32
        } else {
            0.0
        };
        if changed {
            self.from_tick = if reset { tick as f32 } else { self.sample(self.last.unwrap()).tick };
            // Bound catch-up after a long stall. Keep the last interval's
            // pace through small variations in worker completion time.
            self.duration = if reset { 0.0 } else { self.since_commit.max(self.duration * 0.85).min(0.5) };
            self.last = Some(tick);
            self.since_commit = 0.0;
            self.elapsed = 0.0;
        }
        self.elapsed += dt;
        MotionStep {
            #[cfg(feature = "gpu-runtime")]
            frame_seconds: dt,
            changed,
            reset,
            committed_seconds,
            ..self.sample(tick)
        }
    }

    fn sample(&self, tick: u64) -> MotionStep {
        let fraction = if self.duration > 0.0 { (self.elapsed / self.duration).min(1.0) } else { 1.0 };
        MotionStep {
            #[cfg(feature = "gpu-runtime")]
            frame_seconds: 0.,
            committed_seconds: 0.0,
            stalled: self.elapsed - self.duration >= 0.25,
            changed: false,
            reset: false,
            fraction,
            tick: self.from_tick + (tick as f32 - self.from_tick) * fraction,
        }
    }
}

