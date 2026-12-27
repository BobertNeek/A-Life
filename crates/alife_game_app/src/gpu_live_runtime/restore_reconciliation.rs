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

#[cfg(test)]
mod tests {
    use super::*;
    const QUIET: CheckpointShape =
        CheckpointShape { pending_eligibility: false, pending_transaction: false, retained_credit: false };
    const RETAINED: CheckpointShape = CheckpointShape { pending_eligibility: true, retained_credit: true, ..QUIET };
    const UNSEALED: CheckpointShape = CheckpointShape { pending_eligibility: true, pending_transaction: true, ..QUIET };

    #[test]
    fn discarded_unsealed_pending_and_missing_residents_keep_reconciliation() {
        assert!(population_requires_reconciliation(1, [UNSEALED]));
        assert!(population_requires_reconciliation(2, [RETAINED, UNSEALED]));
        assert!(population_requires_reconciliation(2, [RETAINED]));
        assert!(population_requires_reconciliation(1, []));
        assert!(population_requires_reconciliation(1, [CheckpointShape { pending_eligibility: true, ..QUIET }]));
        // Classification is not admission: impossible shapes must still be
        // rejected by save/restore validation, never silently treated as quiet.
        assert!(population_requires_reconciliation(1, [CheckpointShape { retained_credit: true, ..UNSEALED }]));
    }
}
