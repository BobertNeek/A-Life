//! Read-only accounting of committed GPU learning receipts for matched Island runs.
use super::{BTreeMap, Deserialize, GpuLiveBrainRuntime, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct IndividualLearning {
    pub receipts: u64,
    pub nonzero_receipts: u64,
    /// Repeated changes to the same weight count once per update.
    pub fast_weight_changes: u64,
    pub max_abs_delta: f32,
}

impl IndividualLearning {
    fn record(&mut self, changed: u32, magnitude: f32) {
        self.receipts += 1;
        self.nonzero_receipts += u64::from(magnitude > 0.0);
        self.fast_weight_changes += u64::from(changed);
        self.max_abs_delta = self.max_abs_delta.max(magnitude);
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GpuLearningEvidence {
    pub observed_ticks: u64,
    pub authority_receipts: u64,
    pub post_seal_failures: u64,
    pub by_organism: BTreeMap<u64, IndividualLearning>,
}

impl GpuLearningEvidence {
    // Called once per progressed tick, including the last tick of an animal's life.
    pub(super) fn observe(&mut self, runtime: &GpuLiveBrainRuntime) {
        self.observed_ticks += 1;
        self.authority_receipts += runtime.last_gpu_authority_receipts().len() as u64;
        self.post_seal_failures += runtime.last_post_seal_learning_failures().len() as u64;
        for receipt in runtime.last_learning_receipts() {
            self.by_organism
                .entry(receipt.handle.organism_id().raw())
                .or_default()
                .record(receipt.fast_weights_changed, receipt.max_abs_delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_commits_separately_from_changes_and_preserve_individuals() {
        let mut evidence = GpuLearningEvidence::default();
        let first = evidence.by_organism.entry(1).or_default();
        first.record(0, 0.);
        first.record(2, 0.125);
        first.record(1, 0.0625);
        assert_eq!(
            *first,
            IndividualLearning { receipts: 3, nonzero_receipts: 2, fast_weight_changes: 3, max_abs_delta: 0.125 }
        );
        evidence.by_organism.entry(2).or_default().record(0, 0.);
        let saved = serde_json::to_vec(&evidence).unwrap();
        let restored: GpuLearningEvidence = serde_json::from_slice(&saved).unwrap();
        assert_eq!(restored, evidence);
        assert_eq!(restored.by_organism[&2].nonzero_receipts, 0);
    }
}
