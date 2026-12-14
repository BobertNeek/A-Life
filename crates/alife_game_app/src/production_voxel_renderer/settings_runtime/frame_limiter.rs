//! Limit presentation without spinning or changing the system timer period.
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct FrameLimiter {
    previous: Option<Instant>,
    #[cfg(windows)]
    timer: std::sync::OnceLock<Option<std::os::windows::io::OwnedHandle>>,
}

impl FrameLimiter {
    pub(super) fn pace(&mut self, cap: Option<u32>) {
        let Some(fps) = cap.filter(|fps| *fps > 0) else {
            self.previous = None;
            return;
        };
        let period = Duration::from_secs_f64(1.0 / f64::from(fps));
        let now = Instant::now();
        let Some(previous) = self.previous else {
            self.previous = Some(now);
            return;
        };
        let deadline = previous + period;
        if deadline > now {
            self.wait_until(deadline);
        }
        self.previous = Some(frame_anchor(deadline, Instant::now(), period));
    }

    fn wait_until(&self, deadline: Instant) {
        #[cfg(windows)]
        if let Some(timer) = self.timer.get_or_init(create_timer) {
            if wait_on_timer(timer, deadline) {
                return;
            }
        }
        // Older Windows versions and other platforms retain the portable path.
        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
    }
}

fn frame_anchor(deadline: Instant, actual: Instant, period: Duration) -> Instant {
    // Avoid accumulating timer jitter. After a stall, restart without a burst
    // of short frames that would fight the player's selected cap.
    if actual.saturating_duration_since(deadline) < period / 4 {
        deadline
    } else {
        actual
    }
}

#[cfg(windows)]
fn create_timer() -> Option<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::Threading::{
        CreateWaitableTimerExW, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS,
    };
    // SAFETY: Null security attributes and name request a new, private timer.
    // Transfer its sole owning handle to Rust only on success.
    unsafe {
        let raw = CreateWaitableTimerExW(
            std::ptr::null(),
            std::ptr::null(),
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            TIMER_ALL_ACCESS,
        );
        (!raw.is_null()).then(|| OwnedHandle::from_raw_handle(raw))
    }
}

#[cfg(windows)]
fn wait_on_timer(timer: &std::os::windows::io::OwnedHandle, deadline: Instant) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::{
        Foundation::WAIT_OBJECT_0,
        System::Threading::{SetWaitableTimer, WaitForSingleObject},
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return true;
    }
    // Negative due times are relative, in 100 ns units.
    let due = -(remaining.as_nanos().div_ceil(100) as i64);
    let timeout = remaining.as_millis() as u32 + 10;
    // SAFETY: The borrowed timer lives through both calls. The due time is
    // read synchronously and the one-shot timer has no callbacks.
    unsafe {
        let handle = timer.as_raw_handle();
        SetWaitableTimer(handle, &due, 0, None, std::ptr::null(), 0) != 0
            && WaitForSingleObject(handle, timeout) == WAIT_OBJECT_0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_oversleeps_do_not_accumulate_and_stalls_reset_the_clock() {
        let start = Instant::now();
        let period = Duration::from_secs_f64(1. / 60.);
        let mut anchor = start;
        for _ in 0..600 {
            let deadline = anchor + period;
            anchor = frame_anchor(deadline, deadline + Duration::from_micros(600), period);
        }
        assert_eq!(anchor, start + period * 600);
        let late = anchor + Duration::from_millis(98);
        assert_eq!(frame_anchor(anchor + period, late, period), late);
    }

    #[test]
    fn unlimited_mode_drops_the_old_deadline() {
        let mut limiter = FrameLimiter::default();
        limiter.pace(Some(60));
        assert!(limiter.previous.is_some());
        limiter.pace(None);
        assert!(limiter.previous.is_none());
    }
}
