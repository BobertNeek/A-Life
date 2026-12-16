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
    pub checkpoint_tick: Tick,
    pub destination: PathBuf,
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

    pub(super) fn request_manual(&mut self, request: ManualCheckpointRequestV1) -> ExactCheckpointRequestDispositionV1 {
        use ExactCheckpointRequestDispositionV1 as D;
        use ExactPopulationCheckpointStageV1 as S;
        if self.stage == S::Failed {
            return D::Busy;
        }
        let Some(active_tick) = self.active.as_ref().map(|a| a.checkpoint_tick) else { return D::Busy };
        let past_permit = matches!(self.stage, S::DeferredJournalPublishing | S::Complete);
        if let Some(pending) = self.pending_manual.as_mut() {
            if pending.destination != request.destination {
                return D::Busy;
            }
            pending.checkpoint_tick = pending.checkpoint_tick.max(request.checkpoint_tick);
            if active_tick < pending.checkpoint_tick || past_permit {
                self.checkpoint_needed_after_current = true;
            }
            return D::ManualCoalesced;
        }
        if active_tick < request.checkpoint_tick || past_permit {
            self.checkpoint_needed_after_current = true;
        }
        self.pending_manual = Some(request);
        D::ManualQueued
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
        let active_tick =
            self.active.as_ref().ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?.checkpoint_tick;
        if self.pending_manual.as_ref().is_some_and(|r| r.checkpoint_tick > active_tick) {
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
                checkpoint_tick: Tick::new(99),
                destination: req.destination
            }),
            D::Busy
        );
        assert_eq!(format!("{c:?}"), snap);
    }
}
