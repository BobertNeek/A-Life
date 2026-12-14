//! Sample the detailed HUD only while visible. The FPS counter itself still
//! receives every frame, but human-readable text need not reflow every frame.
use super::{DiagnosticsStore, PerformanceOverlayMode};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Readout {
    mode: PerformanceOverlayMode,
    last: Option<Instant>,
    #[cfg(windows)]
    cpu: Option<CpuTimes>,
}

impl Readout {
    pub(super) fn refresh_due(&mut self, mode: PerformanceOverlayMode, now: Instant) -> bool {
        if self.mode != mode {
            *self = Self {
                mode,
                ..Self::default()
            };
        }
        if mode == PerformanceOverlayMode::Off
            || self
                .last
                .is_some_and(|last| now.duration_since(last) < Duration::from_millis(250))
        {
            return false;
        }
        self.last = Some(now);
        true
    }

    #[cfg(windows)]
    pub(super) fn process_usage(&mut self, _: Option<&DiagnosticsStore>) -> String {
        let (current, memory) = process_sample();
        let cpu = self
            .cpu
            .zip(current)
            .and_then(|(old, new)| new.percent_since(old));
        self.cpu = current;
        usage_label(cpu, memory)
    }

    #[cfg(not(windows))]
    pub(super) fn process_usage(&mut self, diagnostics: Option<&DiagnosticsStore>) -> String {
        use bevy::diagnostic::SystemInformationDiagnosticsPlugin as Info;
        let value = |path| diagnostics?.get(path)?.smoothed();
        // Bevy 0.18 reports the process working set in GiB.
        usage_label(
            value(&Info::PROCESS_CPU_USAGE),
            value(&Info::PROCESS_MEM_USAGE),
        )
    }
}

fn usage_label(cpu: Option<f64>, memory_gib: Option<f64>) -> String {
    let cpu = cpu.map_or_else(|| "—".to_owned(), |value| format!("{value:.0}%"));
    let ram = memory_gib.map_or_else(|| "—".to_owned(), |value| format!("{value:.2} GiB"));
    format!("CPU {cpu} | RAM {ram}")
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct CpuTimes {
    process: u64,
    total: u64,
}

#[cfg(windows)]
impl CpuTimes {
    fn percent_since(self, old: Self) -> Option<f64> {
        let total = self.total.checked_sub(old.total)?;
        let process = self.process.checked_sub(old.process)?;
        (total > 0).then(|| (100. * process as f64 / total as f64).min(100.))
    }
}

#[cfg(windows)]
fn process_sample() -> (Option<CpuTimes>, Option<f64>) {
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::{
            ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
            Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes},
        },
    };
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    let [mut start, mut exit, mut kernel, mut user, mut idle, mut all_kernel, mut all_user] =
        [FILETIME::default(); 7];
    let mut memory = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: The current-process pseudo-handle needs no close. Each call writes
    // to independent local ABI records and retains no pointers.
    let (times_ok, memory_ok) = unsafe {
        let handle = GetCurrentProcess();
        let times_ok = GetProcessTimes(handle, &mut start, &mut exit, &mut kernel, &mut user) != 0
            && GetSystemTimes(&mut idle, &mut all_kernel, &mut all_user) != 0;
        (
            times_ok,
            K32GetProcessMemoryInfo(handle, &mut memory, memory.cb) != 0,
        )
    };
    let times = times_ok.then(|| CpuTimes {
        process: ticks(kernel) + ticks(user),
        // The system kernel total already includes idle time.
        total: ticks(all_kernel) + ticks(all_user),
    });
    let memory_gib = memory_ok.then(|| memory.WorkingSetSize as f64 / 1_073_741_824.);
    (times, memory_gib)
}

#[cfg(test)]
mod tests {
    use super::*;
    use PerformanceOverlayMode::{Detailed, FpsOnly, Off};

    #[test]
    fn hidden_readout_is_idle_and_changes_take_effect_immediately() {
        let mut display = Readout::default();
        let now = Instant::now();
        assert!(!display.refresh_due(Off, now));
        assert!(display.refresh_due(FpsOnly, now));
        assert!(!display.refresh_due(FpsOnly, now + Duration::from_millis(120)));
        assert!(display.refresh_due(Detailed, now + Duration::from_millis(121)));
        assert!(display.refresh_due(Detailed, now + Duration::from_millis(371)));
        assert!(!display.refresh_due(Off, now + Duration::from_secs(1)));
        assert!(display.refresh_due(Detailed, now + Duration::from_secs(1)));
    }

    #[cfg(windows)]
    #[test]
    fn process_meter_uses_capacity_deltas_and_resets_after_hiding() {
        let old = CpuTimes {
            process: 50,
            total: 700,
        };
        let new = CpuTimes {
            process: 75,
            total: 900,
        };
        assert_eq!(new.percent_since(old), Some(12.5));
        assert_eq!(old.percent_since(old), None);
        assert_eq!(old.percent_since(new), None);
        let mut display = Readout::default();
        let now = Instant::now();
        assert!(display.refresh_due(Detailed, now));
        let first = display.process_usage(None);
        assert!(!first.contains('%'));
        assert!(first.ends_with("GiB"));
        assert!(display.cpu.is_some());
        assert!(!display.refresh_due(Off, now));
        assert!(display.cpu.is_none());
    }
}
