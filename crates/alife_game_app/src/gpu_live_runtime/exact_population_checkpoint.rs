use std::path::PathBuf;

use alife_core::{ScaffoldContractError, Tick};

pub(super) const EXACT_POPULATION_CHECKPOINT_TRANSACTION_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExactPopulationCheckpointStageV1 {
    Idle,
    CaptureSubmitted,
    MappingPending,
    CpuBytesReady,
    Encoding,
    ManifestPrepared,
    CasCommitted,
    ReloadValidated,
    DurablePermitInstalled,
    DeferredJournalPublishing,
    Complete,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ExactPopulationCheckpointIdentityV1 {
    pub schema_version: u16,
    pub transaction_id: u64,
    pub checkpoint_tick: Tick,
    pub expected_base_digest: String,
}

impl ExactPopulationCheckpointIdentityV1 {
    pub(super) fn try_new(
        transaction_id: u64,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> Result<Self, ScaffoldContractError> {
        if transaction_id == 0 || expected_base_digest.is_empty() {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(Self {
            schema_version: EXACT_POPULATION_CHECKPOINT_TRANSACTION_SCHEMA_VERSION,
            transaction_id,
            checkpoint_tick,
            expected_base_digest,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ManualCheckpointRequestV1 {
    // A paused world can change without advancing its tick. Only a capture
    // started after this request can contain all of those edits.
    pub earliest_transaction: u64,
    pub checkpoint_tick: Tick,
    pub destination: PathBuf,
}

impl ManualCheckpointRequestV1 {
    fn covered_by(&self, identity: &ExactPopulationCheckpointIdentityV1) -> bool {
        identity.transaction_id >= self.earliest_transaction && identity.checkpoint_tick >= self.checkpoint_tick
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExactCheckpointRequestDispositionV1 {
    Started { transaction_id: u64 },
    CoalescedWithActive,
    FollowUpQueued,
    FollowUpAlreadyQueued,
    ManualQueued,
    ManualCoalesced,
    Busy,
}

#[derive(Debug, Clone)]
pub(super) struct ExactPopulationCheckpointCoordinatorV1 {
    next_transaction_id: u64,
    active: Option<ExactPopulationCheckpointIdentityV1>,
    stage: ExactPopulationCheckpointStageV1,
    checkpoint_needed_after_current: bool,
    pending_manual: Option<ManualCheckpointRequestV1>,
}

impl Default for ExactPopulationCheckpointCoordinatorV1 {
    fn default() -> Self {
        Self {
            next_transaction_id: 1,
            active: None,
            stage: ExactPopulationCheckpointStageV1::Idle,
            checkpoint_needed_after_current: false,
            pending_manual: None,
        }
    }
}

impl ExactPopulationCheckpointCoordinatorV1 {
    pub(super) const fn is_active(&self) -> bool {
        self.active.is_some()
    }
    pub(super) const fn stage(&self) -> ExactPopulationCheckpointStageV1 {
        self.stage
    }
    pub(super) fn active_identity(&self) -> Option<&ExactPopulationCheckpointIdentityV1> {
        self.active.as_ref()
    }

    #[cfg(feature = "gpu-tests")]
    pub(super) fn force_pre_worker_transition_failure_for_test(&mut self) {
        self.stage = ExactPopulationCheckpointStageV1::Encoding;
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    pub(super) const fn checkpoint_needed_after_current(&self) -> bool {
        self.checkpoint_needed_after_current
    }

    fn start_transaction(
        &mut self,
        checkpoint_tick: Tick,
        expected_base_digest: String,
        initial_stage: ExactPopulationCheckpointStageV1,
    ) -> Result<u64, ScaffoldContractError> {
        let tx = self.next_transaction_id;
        let next = tx.checked_add(1).ok_or(ScaffoldContractError::InvalidId)?;
        let identity = ExactPopulationCheckpointIdentityV1::try_new(tx, checkpoint_tick, expected_base_digest)?;
        self.active = Some(identity);
        self.next_transaction_id = next;
        self.stage = initial_stage;
        Ok(tx)
    }

    pub(super) fn request_exact(
        &mut self,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> Result<ExactCheckpointRequestDispositionV1, ScaffoldContractError> {
        use ExactCheckpointRequestDispositionV1 as D;
        use ExactPopulationCheckpointStageV1 as S;
        if self.stage == S::Failed {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        if let Some(active) = &self.active {
            if active.checkpoint_tick == checkpoint_tick && active.expected_base_digest == expected_base_digest {
                return Ok(D::CoalescedWithActive);
            }
            return Ok(if self.checkpoint_needed_after_current {
                D::FollowUpAlreadyQueued
            } else {
                self.checkpoint_needed_after_current = true;
                D::FollowUpQueued
            });
        }
        if self.stage != S::Idle {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let transaction_id = self.start_transaction(checkpoint_tick, expected_base_digest, S::CaptureSubmitted)?;
        Ok(D::Started { transaction_id })
    }

    /// Resume only the journal half of the last installed permit. Its GPU
    /// generation was already consumed by capture or restore admission.
    pub(super) fn resume_completed_sleep_permit(
        &mut self,
        transaction_id: u64,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> Result<(), ScaffoldContractError> {
        if self.stage != ExactPopulationCheckpointStageV1::Idle
            || self.active.is_some()
            || self.pending_manual.is_some()
            || self.checkpoint_needed_after_current
            || transaction_id.checked_add(1) != Some(self.next_transaction_id)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.active =
            Some(ExactPopulationCheckpointIdentityV1::try_new(transaction_id, checkpoint_tick, expected_base_digest)?);
        self.stage = ExactPopulationCheckpointStageV1::DurablePermitInstalled;
        Ok(())
    }

    pub(super) fn admit_durable_recommit(
        &mut self,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> Result<u64, ScaffoldContractError> {
        if self.active.is_some() || self.stage != ExactPopulationCheckpointStageV1::Idle {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.start_transaction(
            checkpoint_tick,
            expected_base_digest,
            ExactPopulationCheckpointStageV1::DurablePermitInstalled,
        )
    }

    pub(super) const fn next_transaction_id(&self) -> u64 {
        self.next_transaction_id
    }

    pub(super) const fn manual_pending(&self) -> bool {
        self.pending_manual.is_some()
    }

    pub(super) fn request_manual(&mut self, request: ManualCheckpointRequestV1) -> ExactCheckpointRequestDispositionV1 {
        use ExactCheckpointRequestDispositionV1 as D;
        use ExactPopulationCheckpointStageV1 as S;
        if self.stage == S::Failed {
            return D::Busy;
        }
        let Some(active) = &self.active else { return D::Busy };
        let disposition = if let Some(pending) = &mut self.pending_manual {
            if pending.destination != request.destination {
                return D::Busy;
            }
            pending.checkpoint_tick = pending.checkpoint_tick.max(request.checkpoint_tick);
            pending.earliest_transaction = pending.earliest_transaction.max(request.earliest_transaction);
            D::ManualCoalesced
        } else {
            self.pending_manual = Some(request);
            D::ManualQueued
        };
        if matches!(self.stage, S::DeferredJournalPublishing | S::Complete)
            || self.pending_manual.as_ref().is_some_and(|r| !r.covered_by(active))
        {
            self.checkpoint_needed_after_current = true;
        }
        disposition
    }

    pub(super) fn transition(&mut self, next: ExactPopulationCheckpointStageV1) -> Result<(), ScaffoldContractError> {
        use ExactPopulationCheckpointStageV1 as S;
        let valid = matches!(
            (self.stage, next),
            (S::CaptureSubmitted, S::MappingPending)
                | (S::MappingPending, S::CpuBytesReady)
                | (S::CpuBytesReady, S::Encoding)
                | (S::Encoding, S::ManifestPrepared)
                | (S::ManifestPrepared, S::CasCommitted)
                | (S::CasCommitted, S::ReloadValidated)
                | (S::ReloadValidated, S::DurablePermitInstalled)
                | (S::DurablePermitInstalled, S::DeferredJournalPublishing | S::Complete)
                | (S::DeferredJournalPublishing, S::Complete)
        );
        if !valid {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.stage = next;
        Ok(())
    }

    pub(super) fn fail_stop(&mut self) {
        self.stage = ExactPopulationCheckpointStageV1::Failed;
    }

    pub(super) fn take_pending_manual_after_durable_permit(
        &mut self,
    ) -> Result<Option<ManualCheckpointRequestV1>, ScaffoldContractError> {
        if self.stage != ExactPopulationCheckpointStageV1::DurablePermitInstalled {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let active = self.active.as_ref().ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        if self.pending_manual.as_ref().is_some_and(|r| !r.covered_by(active)) {
            return Ok(None);
        }
        Ok(self.pending_manual.take())
    }

    pub(super) fn finish(&mut self) -> Result<bool, ScaffoldContractError> {
        if self.stage != ExactPopulationCheckpointStageV1::Complete
            || self.active.is_none()
            || (self.pending_manual.is_some() && !self.checkpoint_needed_after_current)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.active = None;
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(std::mem::take(&mut self.checkpoint_needed_after_current))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ExactCheckpointRequestDispositionV1 as D;
    use ExactPopulationCheckpointStageV1 as S;

    #[test]
    fn a_repeated_save_at_the_same_tick_requires_one_fresh_capture() {
        let mut c = ExactPopulationCheckpointCoordinatorV1::default();
        let tick = Tick::new(10);
        let mut request = ManualCheckpointRequestV1 {
            earliest_transaction: c.next_transaction_id(),
            checkpoint_tick: tick,
            destination: "island.json".into(),
        };
        let publish = |c: &mut ExactPopulationCheckpointCoordinatorV1| {
            for stage in [
                S::MappingPending,
                S::CpuBytesReady,
                S::Encoding,
                S::ManifestPrepared,
                S::CasCommitted,
                S::ReloadValidated,
                S::DurablePermitInstalled,
            ] {
                c.transition(stage).unwrap();
            }
            let manual = c.take_pending_manual_after_durable_permit().unwrap();
            c.transition(S::Complete).unwrap();
            (manual, c.finish().unwrap())
        };
        c.request_exact(tick, "before".into()).unwrap();
        assert_eq!(c.request_manual(request.clone()), D::ManualQueued);
        assert!(!c.checkpoint_needed_after_current());
        request.earliest_transaction = c.next_transaction_id();
        for _ in 0..2 {
            assert_eq!(c.request_manual(request.clone()), D::ManualCoalesced);
        }
        assert_eq!(publish(&mut c), (None, true));
        assert!(c.manual_pending());
        c.request_exact(tick, "after".into()).unwrap();
        assert_eq!(publish(&mut c), (Some(request), false));
        assert!(!c.manual_pending());
    }

    #[test]
    fn ordered_checkpoint_coalesces_follow_ups_and_fail_stops_on_terminal_error() {
        let mut c = ExactPopulationCheckpointCoordinatorV1::default();
        assert_eq!(c.request_exact(Tick::new(10), "base-a".into()).unwrap(), D::Started { transaction_id: 1 });
        assert_eq!(c.request_exact(Tick::new(10), "base-a".into()).unwrap(), D::CoalescedWithActive);
        assert_eq!(c.request_exact(Tick::new(11), "base-a".into()).unwrap(), D::FollowUpQueued);
        assert_eq!(c.request_exact(Tick::new(12), "base-a".into()).unwrap(), D::FollowUpAlreadyQueued);
        assert!(c.checkpoint_needed_after_current());
        assert!(c.transition(S::CasCommitted).is_err());
        for stage in [
            S::MappingPending,
            S::CpuBytesReady,
            S::Encoding,
            S::ManifestPrepared,
            S::CasCommitted,
            S::ReloadValidated,
            S::DurablePermitInstalled,
            S::Complete,
        ] {
            c.transition(stage).unwrap();
        }
        assert!(c.finish().unwrap());
        assert_eq!(c.stage(), S::Idle);

        // An invalid follow-up must leave the coordinator idle and retryable.
        assert!(c.request_exact(Tick::new(30), String::new()).is_err());
        assert!(!c.is_active() && c.stage() == S::Idle);
        assert_eq!(c.request_exact(Tick::new(30), "base-c".into()).unwrap(), D::Started { transaction_id: 2 });
        let req = ManualCheckpointRequestV1 {
            earliest_transaction: c.next_transaction_id(),
            checkpoint_tick: Tick::new(31),
            destination: PathBuf::from("manual-terminal.json"),
        };
        assert_eq!(c.request_manual(req.clone()), D::ManualQueued);
        c.fail_stop();
        assert!(c.is_active() && c.stage() == S::Failed);
        let snap = format!("{c:?}");
        assert!(matches!(
            c.request_exact(Tick::new(30), "base-c".into()),
            Err(ScaffoldContractError::ConsolidationGenerationMismatch)
        ));
        assert!(matches!(
            c.request_exact(Tick::new(31), "base-c".into()),
            Err(ScaffoldContractError::ConsolidationGenerationMismatch)
        ));
        assert_eq!(
            c.request_manual(ManualCheckpointRequestV1 {
                earliest_transaction: c.next_transaction_id(),
                checkpoint_tick: Tick::new(99),
                destination: req.destination
            }),
            D::Busy
        );
        assert_eq!(format!("{c:?}"), snap);
    }

    #[test]
    fn paused_completed_sleep_resumes_only_the_latest_idle_generation() {
        let mut c = ExactPopulationCheckpointCoordinatorV1::default();
        let tick = Tick::new(12);
        let finish = |c: &mut ExactPopulationCheckpointCoordinatorV1| {
            c.transition(S::DeferredJournalPublishing).unwrap();
            c.transition(S::Complete).unwrap();
            assert!(!c.finish().unwrap());
        };
        let first = c.admit_durable_recommit(tick, "first".into()).unwrap();
        assert!(c.resume_completed_sleep_permit(first, tick, "first".into()).is_err());
        finish(&mut c);
        let second = c.admit_durable_recommit(tick, "second".into()).unwrap();
        finish(&mut c);
        assert!(c.resume_completed_sleep_permit(first, tick, "first".into()).is_err());
        assert!(c.resume_completed_sleep_permit(second, tick, String::new()).is_err());
        assert_eq!(c.stage(), S::Idle);
        c.resume_completed_sleep_permit(second, tick, "second".into()).unwrap();
        assert_eq!(c.stage(), S::DurablePermitInstalled);
        assert_eq!(c.active_identity().unwrap().transaction_id, second);
        assert_eq!(c.take_pending_manual_after_durable_permit().unwrap(), None);
        finish(&mut c);
        assert_eq!(c.request_exact(tick, "next".into()).unwrap(), D::Started { transaction_id: second + 1 });
    }
}
