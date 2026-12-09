//! Per-interval actuator arithmetic for the explicit awake candidate.
//! Distance is not elapsed time: a slower full-interval command still consumes
//! the whole actuator interval. Blocked effort can consume time without motion.
use alife_core::ScaffoldContractError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TranslationIntervalBudget {
    full_speed_distance: f32,
    pub(super) spent_time: f32,
    pub(super) traveled_path: f32,
}

impl TranslationIntervalBudget {
    pub(super) fn new(full_speed_distance: f32) -> Result<Self, ScaffoldContractError> {
        if !full_speed_distance.is_finite() || full_speed_distance < 0.0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(Self {
            full_speed_distance,
            spent_time: 0.0,
            traveled_path: 0.0,
        })
    }

    /// Record one staged, physically executed segment/attempt. `speed_distance`
    /// is that route's distance at its actual bounded speed for one full tick.
    /// `duration` is its allocated fraction of the same tick, not a second tick.
    pub(super) fn consume(
        &mut self,
        speed_distance: f32,
        duration: f32,
        actual_path: f32,
    ) -> Result<(), ScaffoldContractError> {
        if !speed_distance.is_finite()
            || !duration.is_finite()
            || !actual_path.is_finite()
            || speed_distance < 0.0
            || speed_distance > self.full_speed_distance
            || !(0.0..=1.0).contains(&duration)
            || actual_path < 0.0
            || duration > 1.0 - self.spent_time
            || actual_path > speed_distance * duration + 1e-6 * self.full_speed_distance.max(1.0)
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.spent_time += duration;
        self.traveled_path += actual_path;
        Ok(())
    }
}
