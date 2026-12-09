//! Experimental read-only terminal consumption context, not an action policy.
//! Appearance-only is an explicit lossy lookup, never a claim of known chemistry.
//! No current sensory lane, memory record, reward, or neural weight is modified.

pub const MAX_RECORDS: usize = 64;
pub const MAX_SOURCES: usize = 4;

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Source {
    /// None identifies an ordinary memory ID. Channel observations use their
    /// sealed sequence as the collection-local ID and carry explicit provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<alife_core::MotorChannel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_digest: Option<[u64; 4]>,
    pub memory_id: u64,
    pub sequence_id: u64,
    pub action_id: u32,
    pub tracked_object_id: u64,
    pub last_tick: u64,
    pub observed_hunger_delta: f32,
    pub observed_danger: f32,
    pub confidence: f32,
    pub appearance: [f32; 9],
}

#[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
pub struct Context {
    /// Explicit terminal consumption sources. These are not Approach outcomes.
    pub sources: Vec<Source>,
    pub experienced_hunger_delta: f32,
    pub experienced_danger: f32,
    /// Discounted because contact chemistry and other properties are not compared.
    pub confidence: f32,
    pub hunger_now: f32,
    /// Need-sensitive summary, NOT a logit or immediate Approach prediction.
    pub desirability: f32,
    pub comparisons: usize,
}

#[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
pub enum Error {
    InvalidInput,
    BudgetExceeded,
}

/// Requires an explicitly chosen appearance-only policy at the adapter boundary.
/// This is a bounded aggregate over already-qualified actual consumption records.
/// No-match returns None, not a fabricated measured-neutral experience.
pub fn summarize(
    appearance: [f32; 9],
    hunger: f32,
    records: &[Source],
) -> Result<Option<Context>, Error> {
    if records.len() > MAX_RECORDS {
        return Err(Error::BudgetExceeded);
    }
    if !appearance
        .iter()
        .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
        || !hunger.is_finite()
        || !(0.0..=1.0).contains(&hunger)
    {
        return Err(Error::InvalidInput);
    }
    // A completely silent appearance is not enough evidence for generalization.
    if appearance.iter().all(|v| *v == 0.0) {
        return Ok(None);
    }
    let mut selected = Vec::new();
    for r in records {
        if r.memory_id == 0
            || r.sequence_id == 0
            || r.action_id == 0
            || r.tracked_object_id == 0
            || !r.observed_hunger_delta.is_finite()
            || !(-1.0..=1.0).contains(&r.observed_hunger_delta)
            || !r.observed_danger.is_finite()
            || !(0.0..=1.0).contains(&r.observed_danger)
            || !r.confidence.is_finite()
            || !(0.0..=1.0).contains(&r.confidence)
            || !r
                .appearance
                .iter()
                .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
        {
            return Err(Error::InvalidInput);
        }
        if appearance
            .iter()
            .zip(r.appearance)
            .all(|(a, b)| (a - b).abs() <= 0.05)
        {
            selected.push(*r);
        }
    }
    // Stable, bounded evidence selection, not target-ID preference or reward ranking.
    selected.sort_by_key(|r| (std::cmp::Reverse(r.last_tick), r.memory_id));
    selected.truncate(MAX_SOURCES);
    if selected.is_empty() {
        return Ok(None);
    }
    let total: f32 = selected.iter().map(|r| r.confidence).sum();
    if total <= 0.0 {
        return Ok(None);
    }
    let delta = selected
        .iter()
        .map(|r| r.observed_hunger_delta * r.confidence)
        .sum::<f32>()
        / total;
    let danger = selected
        .iter()
        .map(|r| r.observed_danger * r.confidence)
        .sum::<f32>()
        / total;
    // Fixed uncertainty discount, not reconstructed availability metadata.
    let confidence = 0.5 * total / selected.len() as f32;
    let relief = -delta;
    let desirability = confidence * (hunger * relief.max(0.0) + relief.min(0.0) - danger);
    Ok(Some(Context {
        sources: selected,
        experienced_hunger_delta: delta,
        experienced_danger: danger,
        confidence,
        hunger_now: hunger,
        desirability,
        comparisons: records.len() * 9,
    }))
}
