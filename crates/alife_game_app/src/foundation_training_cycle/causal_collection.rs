//! Observations of the existing causal collection, never a pacing controller.
use super::Result;
use alife_gpu_backend::GpuTrainingCaptureMetrics;

/// Counter deltas exclude setup/initial checkpointing and final save/PPO. Each
/// committed world tick runs ordinary physics, biology and cognition. Waking
/// captures and unsuccessful no-progress calls are separate observations.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationCausalCollectionMetrics {
    pub schema: u16,
    pub control_start_world_tick: u64,
    pub control_end_world_tick: u64,
    pub committed_world_ticks: u64,
    pub simulation_seconds: f64,
    /// Wall interval from immediately before the first control tick through the
    /// end of collection, including intervening replay/trainer preparation.
    pub collection_wall_seconds: f64,
    pub simulation_seconds_per_wall_second: Option<f64>,
    /// Includes the actual final bootstrap capture when one is collected.
    pub waking_decision_records: usize,
    pub no_progress_calls: u64,
    pub capture: FoundationCausalCaptureMetrics,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationCausalCaptureMetrics {
    pub batch_captures: u64,
    pub captured_rows: u64,
    pub readback_submissions: u64,
    pub bytes_copied: u64,
}

impl FoundationCausalCollectionMetrics {
    pub(super) fn measure(
        start: u64,
        end: u64,
        wall_seconds: f64,
        waking_decision_records: usize,
        no_progress_calls: u64,
        before: GpuTrainingCaptureMetrics,
        after: GpuTrainingCaptureMetrics,
    ) -> Result<Self> {
        if !wall_seconds.is_finite() || wall_seconds < 0.0 {
            return Err("invalid causal collection wall interval".into());
        }
        let ticks = end
            .checked_sub(start)
            .ok_or("causal collection world clock moved backward")?;
        let delta = |end: u64, start: u64| {
            end.checked_sub(start)
                .ok_or("causal collection capture counter moved backward")
        };
        let simulation_seconds = ticks as f64 / f64::from(alife_world::WORLD_TICKS_PER_SECOND);
        let rate = (wall_seconds > 0.0).then(|| simulation_seconds / wall_seconds);
        if rate.is_some_and(|rate| !rate.is_finite()) {
            return Err("causal collection speed ratio overflow".into());
        }
        Ok(Self {
            schema: 1,
            control_start_world_tick: start,
            control_end_world_tick: end,
            committed_world_ticks: ticks,
            simulation_seconds,
            collection_wall_seconds: wall_seconds,
            simulation_seconds_per_wall_second: rate,
            waking_decision_records,
            no_progress_calls,
            capture: FoundationCausalCaptureMetrics {
                batch_captures: delta(after.batch_captures, before.batch_captures)?,
                captured_rows: delta(after.captured_rows, before.captured_rows)?,
                readback_submissions: delta(
                    after.readback_submissions,
                    before.readback_submissions,
                )?,
                bytes_copied: delta(after.bytes_copied, before.bytes_copied)?,
            },
        })
    }
}
