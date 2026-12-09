pub(crate) const PHASE31_SLOW_FRAME_THRESHOLD_NS: u64 = 25_000_000;
pub(crate) const PHASE31_SLOW_FRAME_LIMIT: usize = 100;

pub(crate) trait RankedSlowFrame {
    fn frame_duration_ns(&self) -> u64;
    fn frame_index(&self) -> u64;
}

pub(crate) fn retain_ranked_slow_frame<T: RankedSlowFrame>(slow_frames: &mut Vec<T>, sample: T) {
    if sample.frame_duration_ns() <= PHASE31_SLOW_FRAME_THRESHOLD_NS {
        return;
    }
    slow_frames.push(sample);
    slow_frames.sort_unstable_by(|left, right| {
        right
            .frame_duration_ns()
            .cmp(&left.frame_duration_ns())
            .then_with(|| left.frame_index().cmp(&right.frame_index()))
    });
    slow_frames.truncate(PHASE31_SLOW_FRAME_LIMIT);
}
