//! Classify already validated checkpoint state after restore. Retained sealed
//! credit is preserved; unsealed pending work is discarded and must be saved.

/// Loading is speculative until the caller has also admitted the lineage and
/// the replacement world. Keep the selected generation intact through that
/// entire process, including a paused drain of a restored Completed permit.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PendingRestore {
    /// The verified on-disk tail belongs to the run we rolled back. The first
    /// new edge starts at the exact save, even if that tail filled the journal.
    pub rolled_back_journal: Option<[u64; 4]>,
    /// A missing resident checkpoint or discarded unsealed credit needs a
    /// fresh exact population capture before ordinary journal publication.
    pub requires_exact_checkpoint: bool,
}

#[derive(Clone, Copy)]
pub(super) struct CheckpointShape {
    pub pending_eligibility: bool,
    pub pending_transaction: bool,
    pub retained_credit: bool,
}

pub(super) fn population_requires_reconciliation(
    expected_population: usize,
    checkpoints: impl IntoIterator<Item = CheckpointShape>,
) -> bool {
    let mut count = 0;
    let mut discarded_pending = false;
    for state in checkpoints {
        count += 1;
        discarded_pending |= state.pending_transaction || (state.pending_eligibility && !state.retained_credit);
    }
    count != expected_population || discarded_pending
}

