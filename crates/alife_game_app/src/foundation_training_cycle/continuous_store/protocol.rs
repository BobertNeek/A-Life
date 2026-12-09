//! Strict unpublished-prefix recognition. A complete malformed record is never
//! downgraded to a torn stage, and a first stage owns no run directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeaderOwner {
    Continuous,
    Legacy,
    Shared,
    Unknown,
}

pub(super) fn header_owner(bytes: &[u8], continuous: &[u8; 16], legacy: &[u8; 16]) -> HeaderOwner {
    let new = bytes.starts_with(continuous) || continuous.starts_with(bytes);
    let old = bytes.starts_with(legacy) || legacy.starts_with(bytes);
    match (new, old) {
        (true, false) => HeaderOwner::Continuous,
        (false, true) => HeaderOwner::Legacy,
        (true, true) => HeaderOwner::Shared,
        (false, false) => HeaderOwner::Unknown,
    }
}

pub(super) fn incomplete_stage(bytes: &[u8], magic: &[u8; 16], limit: u64) -> bool {
    if bytes.len() < 16 {
        return magic.starts_with(bytes);
    }
    if &bytes[..16] != magic {
        return false;
    }
    if bytes.len() < 24 {
        return true;
    }
    let length = u64::from_le_bytes(bytes[16..24].try_into().expect("eight bytes"));
    length > 0
        && length <= limit
        && length
            .checked_add(56)
            .is_some_and(|total| (bytes.len() as u64) < total)
}

pub(super) fn effective_sampling_temperature(
    request: f32,
    saved: Option<f32>,
) -> Result<f32, &'static str> {
    let actual = saved.unwrap_or(request);
    if !actual.is_finite() || !(0.0001..=128.).contains(&actual) {
        return Err("retained sampling temperature exceeds continuous admission bounds");
    }
    Ok(actual)
}

/// The producer's existing snapshot admission predicate, with an explicit clock
/// for deterministic deadline tests. A completed capture has no deadline grace.
pub(super) fn snapshot_boundary(
    consumed: bool,
    request: &super::ResidentContinuousRequest,
    progress: &alife_training::SameIndividualProgressV1,
    actual_temperature: f32,
    now: u64,
) -> Result<(), String> {
    if !consumed {
        return Err("session was not durably dispatched".into());
    }
    if progress.session_nonce != request.seed_range[0] {
        return Err(format!(
            "session nonce {} differs from request {}",
            progress.session_nonce, request.seed_range[0]
        ));
    }
    if progress.trained_rows > request.total_trained_decisions as u64 {
        return Err(format!(
            "trained rows {} exceed request {}",
            progress.trained_rows, request.total_trained_decisions
        ));
    }
    if progress.sampling_temperature.to_bits() != actual_temperature.to_bits() {
        return Err(format!(
            "sampling temperature bits {} differ from retained {}",
            progress.sampling_temperature.to_bits(),
            actual_temperature.to_bits()
        ));
    }
    if now > request.finalization_deadline_unix_seconds {
        return Err(format!(
            "snapshot admission time {now} exceeds finalization deadline {} by {} seconds",
            request.finalization_deadline_unix_seconds,
            now - request.finalization_deadline_unix_seconds
        ));
    }
    Ok(())
}
