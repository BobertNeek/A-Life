//! Strict unpublished-prefix recognition and snapshot admission boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeaderOwner {
    Continuous,
    Legacy,
    Shared,
    Unknown,
}

pub(super) fn header_owner(bytes: &[u8], continuous: &[u8; 16], legacy: &[u8; 16]) -> HeaderOwner {
    let fits = |m: &[u8; 16]| bytes.starts_with(m) || m.starts_with(bytes);
    match (fits(continuous), fits(legacy)) {
        (true, false) => HeaderOwner::Continuous,
        (false, true) => HeaderOwner::Legacy,
        (true, true) => HeaderOwner::Shared,
        (false, false) => HeaderOwner::Unknown,
    }
}

pub(super) fn incomplete_stage(b: &[u8], magic: &[u8; 16], limit: u64) -> bool {
    if b.len() < 16 {
        return magic.starts_with(b);
    }
    if &b[..16] != magic {
        return false;
    }
    if b.len() < 24 {
        return true;
    }
    let len = u64::from_le_bytes(b[16..24].try_into().expect("eight bytes"));
    len > 0 && len <= limit && len.checked_add(56).is_some_and(|t| (b.len() as u64) < t)
}

pub(super) fn effective_sampling_temperature(req: f32, saved: Option<f32>) -> Result<f32, &'static str> {
    let v = saved.unwrap_or(req);
    (v.is_finite() && (0.0001..=128.).contains(&v))
        .then_some(v)
        .ok_or("retained sampling temperature exceeds continuous admission bounds")
}

pub(super) fn snapshot_boundary(
    consumed: bool,
    r: &super::ResidentContinuousRequest,
    p: &alife_training::SameIndividualProgressV1,
    temp: f32,
    now: u64,
) -> Result<(), String> {
    if !consumed {
        Err("session was not durably dispatched".into())
    } else if p.session_nonce != r.seed_range[0] {
        Err(format!("session nonce {} differs from request {}", p.session_nonce, r.seed_range[0]))
    } else if p.trained_rows > r.total_trained_decisions as u64 {
        Err(format!("trained rows {} exceed request {}", p.trained_rows, r.total_trained_decisions))
    } else if p.sampling_temperature.to_bits() != temp.to_bits() {
        Err(format!(
            "sampling temperature bits {} differ from retained {}",
            p.sampling_temperature.to_bits(),
            temp.to_bits()
        ))
    } else if now > r.finalization_deadline_unix_seconds {
        let over = now - r.finalization_deadline_unix_seconds;
        Err(format!(
            "snapshot admission time {now} exceeds finalization deadline {} by {over} seconds",
            r.finalization_deadline_unix_seconds
        ))
    } else {
        Ok(())
    }
}
