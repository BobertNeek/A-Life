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
pub(super) enum ExactCheckpointOrigin {
    Automatic,
    Manual,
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
    last_completed: Option<ExactPopulationCheckpointIdentityV1>,
    origin: ExactCheckpointOrigin,
    stage: ExactPopulationCheckpointStageV1,
    follow_up: Option<ExactCheckpointOrigin>,
    pending_manual: Option<ManualCheckpointRequestV1>,
}

impl Default for ExactPopulationCheckpointCoordinatorV1 {
    fn default() -> Self {
        Self {
            next_transaction_id: 1,
            active: None,
            last_completed: None,
            origin: ExactCheckpointOrigin::Automatic,
            stage: ExactPopulationCheckpointStageV1::Idle,
            follow_up: None,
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
        self.follow_up.is_some()
    }

    pub(super) fn manual_publication_only(&self) -> bool {
        self.stage == ExactPopulationCheckpointStageV1::ManifestPrepared
            && self.origin == ExactCheckpointOrigin::Manual
            && self.follow_up != Some(ExactCheckpointOrigin::Automatic)
            && self.pending_manual.is_some()
    }

    // Only the request that started this capture may be refused. A later
    // click, even at the same tick and destination, owns the next generation.
    pub(super) fn encoding_request(&self) -> Option<&ManualCheckpointRequestV1> {
        let active = self.active.as_ref()?;
        let request = self.pending_manual.as_ref()?;
        (self.stage == ExactPopulationCheckpointStageV1::Encoding
            && self.origin == ExactCheckpointOrigin::Manual
            && match self.follow_up {
                None => request.earliest_transaction == active.transaction_id && request.covered_by(active),
                Some(ExactCheckpointOrigin::Manual) => {
                    request.earliest_transaction == self.next_transaction_id
                        && request.checkpoint_tick >= active.checkpoint_tick
                }
                Some(ExactCheckpointOrigin::Automatic) => false,
            })
        .then_some(request)
    }

    pub(super) fn refuse_manual_encoding(
        &mut self,
        identity: &ExactPopulationCheckpointIdentityV1,
        destination: &std::path::Path,
        tick: Tick,
    ) -> Result<bool, ScaffoldContractError> {
        if self.active.as_ref() != Some(identity)
            || !self.encoding_request().is_some_and(|r| r.destination == destination && r.checkpoint_tick == tick)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let newer = self.follow_up.take().is_some();
        if !newer {
            self.pending_manual = None;
        }
        self.active = None;
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(newer)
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
        self.origin = ExactCheckpointOrigin::Automatic;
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
            // Even a same-tick automatic obligation makes this capture mandatory.
            self.origin = ExactCheckpointOrigin::Automatic;
            if active.checkpoint_tick == checkpoint_tick && active.expected_base_digest == expected_base_digest {
                return Ok(D::CoalescedWithActive);
            }
            return Ok(if self.follow_up.replace(ExactCheckpointOrigin::Automatic).is_some() {
                D::FollowUpAlreadyQueued
            } else {
                D::FollowUpQueued
            });
        }
        if self.stage != S::Idle {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let transaction_id = self.start_transaction(checkpoint_tick, expected_base_digest, S::CaptureSubmitted)?;
        Ok(D::Started { transaction_id })
    }

    pub(super) fn start_manual_capture(
        &mut self,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> Result<u64, ScaffoldContractError> {
        if self.active.is_some() || self.stage != ExactPopulationCheckpointStageV1::Idle {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let tx = self.start_transaction(
            checkpoint_tick,
            expected_base_digest,
            ExactPopulationCheckpointStageV1::CaptureSubmitted,
        )?;
        self.origin = ExactCheckpointOrigin::Manual;
        Ok(tx)
    }

    /// Only the joined worker's verified pre-CAS refusal may take this edge.
    /// A coalesced manual request also fails and must be explicitly resubmitted.
    /// The consumed capture generation is never reused, even at the same tick.
    pub(super) fn cancel_unpublished_manual(
        &mut self,
        transaction_id: u64,
        base: &str,
        destination: &std::path::Path,
        checkpoint_tick: Tick,
    ) -> Result<(), ScaffoldContractError> {
        if !self.manual_publication_only()
            || !self
                .active
                .as_ref()
                .is_some_and(|id| id.transaction_id == transaction_id && id.expected_base_digest == base)
            || !self
                .pending_manual
                .as_ref()
                .is_some_and(|request| request.destination == destination && request.checkpoint_tick == checkpoint_tick)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.active = None;
        self.pending_manual = None;
        self.follow_up = None;
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(())
    }

    /// Resume only the journal half of the last installed permit. Its GPU
    /// generation was already consumed by capture or restore admission.
    pub(super) fn resume_completed_sleep_permit(
        &mut self,
        transaction_id: u64,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> Result<(), ScaffoldContractError> {
        // A refused precommit capture consumes its GPU generation but cannot
        // supersede an installed permit. Require the full last completed identity.
        let identity =
            ExactPopulationCheckpointIdentityV1::try_new(transaction_id, checkpoint_tick, expected_base_digest)?;
        if self.stage != ExactPopulationCheckpointStageV1::Idle
            || self.active.is_some()
            || self.pending_manual.is_some()
            || self.follow_up.is_some()
            || self.last_completed.as_ref() != Some(&identity)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.active = Some(identity);
        self.origin = ExactCheckpointOrigin::Automatic;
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
            self.follow_up.get_or_insert(ExactCheckpointOrigin::Manual);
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

    pub(super) fn finish(&mut self) -> Result<Option<ExactCheckpointOrigin>, ScaffoldContractError> {
        if self.stage != ExactPopulationCheckpointStageV1::Complete
            || self.active.is_none()
            || (self.pending_manual.is_some() && self.follow_up.is_none())
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.last_completed = self.active.take();
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(self.follow_up.take())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ExactCheckpointOrigin::{Automatic, Manual};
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
        assert_eq!(publish(&mut c), (None, Some(Manual)));
        assert!(c.manual_pending());
        c.request_exact(tick, "after".into()).unwrap();
        assert_eq!(publish(&mut c), (Some(request), None));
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
        assert_eq!(c.finish().unwrap(), Some(Automatic));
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
            assert_eq!(c.finish().unwrap(), None);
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

    fn prepare_manual(c: &mut ExactPopulationCheckpointCoordinatorV1, tick: Tick) -> u64 {
        let transaction_id = c.start_manual_capture(tick, "base".into()).unwrap();
        assert_eq!(
            c.request_manual(ManualCheckpointRequestV1 {
                earliest_transaction: transaction_id,
                checkpoint_tick: tick,
                destination: "island.json".into(),
            }),
            D::ManualQueued
        );
        for stage in [S::MappingPending, S::CpuBytesReady, S::Encoding, S::ManifestPrepared] {
            c.transition(stage).unwrap();
        }
        transaction_id
    }

    #[test]
    fn encoding_refusal_preserves_only_a_newer_explicit_request() {
        let tick = Tick::new(29);
        let path = std::path::Path::new("island.json");
        let mut c = ExactPopulationCheckpointCoordinatorV1::default();
        let tx = c.start_manual_capture(tick, "base".into()).unwrap();
        let request =
            ManualCheckpointRequestV1 { earliest_transaction: tx, checkpoint_tick: tick, destination: path.into() };
        assert_eq!(c.request_manual(request.clone()), D::ManualQueued);
        for stage in [S::MappingPending, S::CpuBytesReady, S::Encoding] {
            c.transition(stage).unwrap();
        }
        let active = c.active_identity().unwrap().clone();
        let mut wrong = active.clone();
        wrong.transaction_id += 1;
        assert!(c.refuse_manual_encoding(&wrong, path, tick).is_err());
        assert!(c.refuse_manual_encoding(&active, &path.with_extension("other"), tick).is_err());
        let mut required = c.clone();
        required.request_exact(tick, "base".into()).unwrap();
        assert!(required.refuse_manual_encoding(&active, path, tick).is_err());
        let mut prepared = c.clone();
        prepared.transition(S::ManifestPrepared).unwrap();
        assert!(prepared.refuse_manual_encoding(&active, path, tick).is_err());
        let mut single = c.clone();
        assert!(!single.refuse_manual_encoding(&active, path, tick).unwrap());
        assert!(!single.manual_pending() && !single.is_active() && !single.checkpoint_needed_after_current());
        assert_eq!(single.next_transaction_id(), tx + 1);
        assert_eq!(
            c.request_manual(ManualCheckpointRequestV1 { earliest_transaction: tx + 1, ..request }),
            D::ManualCoalesced
        );
        assert!(c.refuse_manual_encoding(&active, path, tick).unwrap());
        assert!(c.manual_pending() && !c.is_active() && !c.checkpoint_needed_after_current());
        assert_eq!(c.start_manual_capture(tick, "base".into()).unwrap(), tx + 1);
        for stage in [S::MappingPending, S::CpuBytesReady, S::Encoding] {
            c.transition(stage).unwrap();
        }
        assert_eq!(c.encoding_request().unwrap().earliest_transaction, tx + 1);
    }

    #[test]
    fn manual_refusal_consumes_the_capture_but_keeps_the_installed_permit() {
        let mut c = ExactPopulationCheckpointCoordinatorV1::default();
        let tick = Tick::new(23);
        let installed = c.admit_durable_recommit(tick, "installed".into()).unwrap();
        c.transition(S::Complete).unwrap();
        assert_eq!(c.finish().unwrap(), None);
        let tx = prepare_manual(&mut c, tick);
        let path = std::path::Path::new("island.json");
        assert!(c.cancel_unpublished_manual(installed, "base", path, tick).is_err());
        assert!(c.cancel_unpublished_manual(tx, "stale", path, tick).is_err());
        assert!(c.cancel_unpublished_manual(tx, "base", path, Tick::new(22)).is_err());
        assert!(c.cancel_unpublished_manual(tx, "base", &path.with_extension("other"), tick).is_err());
        assert_eq!(
            c.request_manual(ManualCheckpointRequestV1 {
                earliest_transaction: c.next_transaction_id(),
                checkpoint_tick: tick,
                destination: path.into(),
            }),
            D::ManualCoalesced
        );
        c.cancel_unpublished_manual(tx, "base", path, tick).unwrap();
        assert!(!c.manual_pending() && !c.checkpoint_needed_after_current() && !c.is_active());
        assert_eq!(c.stage(), S::Idle);
        assert!(c.cancel_unpublished_manual(tx, "base", path, tick).is_err());
        assert!(c.resume_completed_sleep_permit(tx, tick, "base".into()).is_err());
        assert!(c.resume_completed_sleep_permit(installed, tick, "stale".into()).is_err());
        assert!(c.resume_completed_sleep_permit(installed, Tick::new(24), "installed".into()).is_err());
        c.resume_completed_sleep_permit(installed, tick, "installed".into()).unwrap();
        c.transition(S::Complete).unwrap();
        assert_eq!(c.finish().unwrap(), None);
        assert_eq!(prepare_manual(&mut c, tick), tx + 1);
    }

    #[test]
    fn mandatory_or_postcommit_work_cannot_be_cancelled_as_a_manual_refusal() {
        let mut c = ExactPopulationCheckpointCoordinatorV1::default();
        let tick = Tick::new(17);
        let tx = prepare_manual(&mut c, tick);
        let reject = |c: &mut ExactPopulationCheckpointCoordinatorV1| {
            let before = format!("{c:?}");
            assert!(c.cancel_unpublished_manual(tx, "base", std::path::Path::new("island.json"), tick).is_err());
            assert_eq!(format!("{c:?}"), before);
        };
        let mut same_tick = c.clone();
        assert_eq!(same_tick.request_exact(tick, "base".into()).unwrap(), D::CoalescedWithActive);
        reject(&mut same_tick);
        let mut deferred = c.clone();
        assert_eq!(deferred.request_exact(Tick::new(18), "base".into()).unwrap(), D::FollowUpQueued);
        reject(&mut deferred);
        c.transition(S::CasCommitted).unwrap();
        reject(&mut c);
        c.fail_stop();
        reject(&mut c);
    }
}
