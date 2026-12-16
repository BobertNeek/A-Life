//! Observations of existing causal collection, never a pacing controller.
use super::{ensure, Result};
use alife_gpu_backend::GpuTrainingCaptureMetrics;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationCausalCollectionMetrics {
    pub schema: u16,
    pub control_start_world_tick: u64,
    pub control_end_world_tick: u64,
    pub committed_world_ticks: u64,
    pub simulation_seconds: f64,
    pub collection_wall_seconds: f64,
    pub simulation_seconds_per_wall_second: Option<f64>,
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
        wall: f64,
        waking_decision_records: usize,
        no_progress_calls: u64,
        b: GpuTrainingCaptureMetrics,
        a: GpuTrainingCaptureMetrics,
    ) -> Result<Self> {
        ensure(wall.is_finite() && wall >= 0.0, "invalid causal collection wall interval")?;
        let ticks = end.checked_sub(start).ok_or("causal collection world clock moved backward")?;
        let d = |e: u64, s: u64| e.checked_sub(s).ok_or("causal collection capture counter moved backward");
        let sim = ticks as f64 / f64::from(alife_world::WORLD_TICKS_PER_SECOND);
        let rate = (wall > 0.0).then(|| sim / wall);
        ensure(rate.is_none_or(f64::is_finite), "causal collection speed ratio overflow")?;
        Ok(Self {
            schema: 1,
            control_start_world_tick: start,
            control_end_world_tick: end,
            committed_world_ticks: ticks,
            simulation_seconds: sim,
            collection_wall_seconds: wall,
            simulation_seconds_per_wall_second: rate,
            waking_decision_records,
            no_progress_calls,
            capture: FoundationCausalCaptureMetrics {
                batch_captures: d(a.batch_captures, b.batch_captures)?,
                captured_rows: d(a.captured_rows, b.captured_rows)?,
                readback_submissions: d(a.readback_submissions, b.readback_submissions)?,
                bytes_copied: d(a.bytes_copied, b.bytes_copied)?,
            },
        })
    }
}
