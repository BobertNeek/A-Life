//! Device-free invariants shared by typed Current admission and recovery.
pub(super) fn validate_actor_updates(
    baseline: u32,
    current: u32,
    completed_updates: u64,
) -> Result<(), &'static str> {
    // The producer rejects a zero-actor-step PPO call before incrementing policy.
    // Critic steps are deliberately not inferred from actor update counts.
    if current
        .checked_sub(baseline)
        .is_none_or(|delta| u64::from(delta) < completed_updates)
    {
        return Err("same-individual completed updates exceed retained actor Adam steps");
    }
    Ok(())
}

pub(super) fn validate_session_counts(
    start: u64,
    tick: u64,
    rows: u64,
    updates: u64,
    limit: u64,
) -> Result<(), &'static str> {
    if tick.checked_sub(start).is_none_or(|elapsed| rows > elapsed)
        || rows > limit
        || updates > rows
        || (updates == 0) != (rows == 0)
    {
        return Err(
            "same-individual retained rows/updates exceed actual world progress or request",
        );
    }
    Ok(())
}
