//! Keep a slow exact publication separate from the simulated lifetime.
//! A waiting checkpoint is polled on the same world tick. Only that state
//! may re-enter the runtime. A terminal failure is never retried.
use super::*;

#[derive(Default)]
pub(super) struct Wait<'a> {
    control: Option<&'a Path>,
    pub(super) requests: u64,
    pub(super) stopped: bool,
}

impl<'a> Wait<'a> {
    pub(super) fn new(control: Option<&'a Path>) -> Self {
        Self { control, ..Self::default() }
    }

    pub(super) fn step(
        &mut self,
        runtime: &mut GpuLiveBrainRuntime,
    ) -> Result<Vec<LiveBrainTickSummary>, Box<dyn std::error::Error>> {
        let before = runtime.live_world().tick().raw();
        let mut notice = Instant::now();
        loop {
            match runtime.survivor_tick_outcome()? {
                GpuLiveTickOutcome::Progressed(rows) => {
                    if before.checked_add(1) != Some(runtime.live_world().tick().raw()) {
                        return Err(format!("Expected one world tick after {before}").into());
                    }
                    return Ok(rows);
                }
                GpuLiveTickOutcome::NoProgress(reason) => {
                    let current = runtime.live_world().tick().raw();
                    if !publication_pending(
                        reason,
                        before,
                        current,
                        runtime.persistence_failed_for_shutdown(),
                        runtime.persistence_idle_for_shutdown(),
                    ) {
                        return Err(format!(
                            "GPU hold failed at tick {before} (now {current}): {reason:?}, {}",
                            runtime.persistence_shutdown_diagnostics()
                        )
                        .into());
                    }
                    self.pause(before, &mut notice, runtime)?;
                }
            }
        }
    }

    pub(super) fn finish(&mut self, runtime: &mut GpuLiveBrainRuntime) -> Result<(), Box<dyn std::error::Error>> {
        let tick = runtime.live_world().tick().raw();
        let mut notice = Instant::now();
        loop {
            if runtime.persistence_failed_for_shutdown() || runtime.live_world().tick().raw() != tick {
                return Err(format!(
                    "Final publication failed at tick {tick} (now {}): {}",
                    runtime.live_world().tick().raw(),
                    runtime.persistence_shutdown_diagnostics()
                )
                .into());
            }
            if runtime.persistence_idle_for_shutdown() {
                return Ok(());
            }
            runtime.poll_persistence_for_shutdown()?;
            if !runtime.persistence_terminal_for_shutdown() {
                self.pause(tick, &mut notice, runtime)?;
            }
        }
    }

    fn pause(
        &mut self,
        tick: u64,
        notice: &mut Instant,
        runtime: &GpuLiveBrainRuntime,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if notice.elapsed() >= Duration::from_secs(60) {
            self.report(tick, &runtime.persistence_shutdown_diagnostics())?;
            *notice = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(2));
        Ok(())
    }

    fn report(&mut self, tick: u64, diagnostics: &str) -> Result<(), Box<dyn std::error::Error>> {
        let message = format!("Checkpoint still pending at tick {tick}. {diagnostics}");
        if let Some(directory) = self.control {
            self.requests += 1;
            if !ask_before_exit(directory, self.requests, &message, true)? {
                self.stopped = true;
                return Err(format!("Supervisor stopped the trial. {message}").into());
            }
        } else {
            eprintln!("{message}");
        }
        Ok(())
    }
}

fn publication_pending(reason: GpuLiveNoProgressReason, before: u64, now: u64, failed: bool, idle: bool) -> bool {
    reason == GpuLiveNoProgressReason::CheckpointPublicationPending && before == now && !failed && !idle
}

