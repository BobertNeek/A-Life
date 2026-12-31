use std::path::{Path, PathBuf};

use alife_core::{ContractError, ContractError::ConsolidationGenerationMismatch, ContractResult, Tick};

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

impl ExactPopulationCheckpointStageV1 {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::CaptureSubmitted => "capture_submitted",
            Self::MappingPending => "mapping_pending",
            Self::CpuBytesReady => "cpu_bytes_ready",
            Self::Encoding => "encoding",
            Self::ManifestPrepared => "manifest_prepared",
            Self::CasCommitted => "cas_committed",
            Self::ReloadValidated => "reload_validated",
            Self::DurablePermitInstalled => "durable_permit_installed",
            Self::DeferredJournalPublishing => "deferred_journal_publishing",
            Self::Complete => "complete",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ExactPopulationCheckpointIdentityV1 {
    pub transaction_id: u64,
    pub checkpoint_tick: Tick,
    pub expected_base_digest: String,
}

impl ExactPopulationCheckpointIdentityV1 {
    pub(super) fn try_new(
        transaction_id: u64,
        checkpoint_tick: Tick,
        expected_base_digest: String,
    ) -> ContractResult<Self> {
        bail_if!(transaction_id == 0 || expected_base_digest.is_empty(), ContractError::InvalidId);
        Ok(Self { transaction_id, checkpoint_tick, expected_base_digest })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ManualCheckpointRequestV1 {
    pub earliest_transaction: u64,
    pub checkpoint_tick: Tick,
    pub destination: PathBuf,
}

impl ManualCheckpointRequestV1 {
    fn covered_by(&self, id: &ExactPopulationCheckpointIdentityV1) -> bool {
        id.transaction_id >= self.earliest_transaction && id.checkpoint_tick >= self.checkpoint_tick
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
    pub(super) const fn next_transaction_id(&self) -> u64 {
        self.next_transaction_id
    }
    pub(super) const fn manual_pending(&self) -> bool {
        self.pending_manual.is_some()
    }

    pub(super) fn manual_publication_only(&self) -> bool {
        self.stage == ExactPopulationCheckpointStageV1::ManifestPrepared
            && self.origin == ExactCheckpointOrigin::Manual
            && self.follow_up != Some(ExactCheckpointOrigin::Automatic)
            && self.pending_manual.is_some()
    }

    pub(super) fn encoding_request(&self) -> Option<&ManualCheckpointRequestV1> {
        let (active, req) = (self.active.as_ref()?, self.pending_manual.as_ref()?);
        (self.stage == ExactPopulationCheckpointStageV1::Encoding
            && self.origin == ExactCheckpointOrigin::Manual
            && match self.follow_up {
                None => req.earliest_transaction == active.transaction_id && req.covered_by(active),
                Some(ExactCheckpointOrigin::Manual) => {
                    req.earliest_transaction == self.next_transaction_id
                        && req.checkpoint_tick >= active.checkpoint_tick
                }
                Some(ExactCheckpointOrigin::Automatic) => false,
            })
        .then_some(req)
    }

    pub(super) fn refuse_manual_encoding(
        &mut self,
        identity: &ExactPopulationCheckpointIdentityV1,
        destination: &Path,
        tick: Tick,
    ) -> ContractResult<bool> {
        bail_if!(
            self.active.as_ref() != Some(identity)
                || !self.encoding_request().is_some_and(|r| r.destination == destination && r.checkpoint_tick == tick),
            ConsolidationGenerationMismatch
        );
        let newer = self.follow_up.take().is_some();
        if !newer {
            self.pending_manual = None;
        }
        self.active = None;
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(newer)
    }

    fn start_idle(
        &mut self,
        tick: Tick,
        base: String,
        origin: ExactCheckpointOrigin,
        stage: ExactPopulationCheckpointStageV1,
    ) -> ContractResult<u64> {
        if self.active.is_some() || self.stage != ExactPopulationCheckpointStageV1::Idle {
            return Err(ConsolidationGenerationMismatch);
        }
        let tx = self.next_transaction_id;
        self.next_transaction_id = tx.checked_add(1).ok_or(ContractError::InvalidId)?;
        self.active = Some(ExactPopulationCheckpointIdentityV1::try_new(tx, tick, base)?);
        self.origin = origin;
        self.stage = stage;
        Ok(tx)
    }

    pub(super) fn request_exact(
        &mut self,
        tick: Tick,
        base: String,
    ) -> ContractResult<ExactCheckpointRequestDispositionV1> {
        use ExactCheckpointRequestDispositionV1 as D;
        use ExactPopulationCheckpointStageV1 as S;
        bail_if!(self.stage == S::Failed, ConsolidationGenerationMismatch);
        if let Some(active) = &self.active {
            self.origin = ExactCheckpointOrigin::Automatic;
            if active.checkpoint_tick == tick && active.expected_base_digest == base {
                return Ok(D::CoalescedWithActive);
            }
            return Ok(if self.follow_up.replace(ExactCheckpointOrigin::Automatic).is_some() {
                D::FollowUpAlreadyQueued
            } else {
                D::FollowUpQueued
            });
        }
        let transaction_id = self.start_idle(tick, base, ExactCheckpointOrigin::Automatic, S::CaptureSubmitted)?;
        Ok(D::Started { transaction_id })
    }

    pub(super) fn start_manual_capture(&mut self, tick: Tick, base: String) -> ContractResult<u64> {
        self.start_idle(tick, base, ExactCheckpointOrigin::Manual, ExactPopulationCheckpointStageV1::CaptureSubmitted)
    }

    pub(super) fn admit_durable_recommit(&mut self, tick: Tick, base: String) -> ContractResult<u64> {
        self.start_idle(
            tick,
            base,
            ExactCheckpointOrigin::Automatic,
            ExactPopulationCheckpointStageV1::DurablePermitInstalled,
        )
    }

    pub(super) fn cancel_unpublished_manual(
        &mut self,
        tx: u64,
        base: &str,
        dest: &Path,
        tick: Tick,
    ) -> ContractResult<()> {
        bail_if!(
            !self.manual_publication_only()
                || !self.active.as_ref().is_some_and(|id| id.transaction_id == tx && id.expected_base_digest == base)
                || !self.pending_manual.as_ref().is_some_and(|r| r.destination == dest && r.checkpoint_tick == tick),
            ConsolidationGenerationMismatch
        );
        self.active = None;
        self.pending_manual = None;
        self.follow_up = None;
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(())
    }

    pub(super) fn resume_completed_sleep_permit(&mut self, tx: u64, tick: Tick, base: String) -> ContractResult<()> {
        let id = ExactPopulationCheckpointIdentityV1::try_new(tx, tick, base)?;
        bail_if!(
            self.stage != ExactPopulationCheckpointStageV1::Idle
                || self.active.is_some()
                || self.pending_manual.is_some()
                || self.follow_up.is_some()
                || self.last_completed.as_ref() != Some(&id),
            ConsolidationGenerationMismatch
        );
        self.active = Some(id);
        self.origin = ExactCheckpointOrigin::Automatic;
        self.stage = ExactPopulationCheckpointStageV1::DurablePermitInstalled;
        Ok(())
    }

    pub(super) fn request_manual(&mut self, request: ManualCheckpointRequestV1) -> ExactCheckpointRequestDispositionV1 {
        use ExactCheckpointRequestDispositionV1 as D;
        use ExactPopulationCheckpointStageV1 as S;
        let (false, Some(active)) = (self.stage == S::Failed, &self.active) else { return D::Busy };
        let disp = if let Some(pending) = &mut self.pending_manual {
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
        disp
    }

    pub(super) fn transition(&mut self, next: ExactPopulationCheckpointStageV1) -> ContractResult<()> {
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
        bail_if!(!valid, ConsolidationGenerationMismatch);
        self.stage = next;
        Ok(())
    }

    pub(super) fn fail_stop(&mut self) {
        self.stage = ExactPopulationCheckpointStageV1::Failed;
    }

    pub(super) fn take_pending_manual_after_durable_permit(
        &mut self,
    ) -> ContractResult<Option<ManualCheckpointRequestV1>> {
        if self.stage != ExactPopulationCheckpointStageV1::DurablePermitInstalled {
            return Err(ConsolidationGenerationMismatch);
        }
        let active = self.active.as_ref().ok_or(ConsolidationGenerationMismatch)?;
        Ok(self.pending_manual.take_if(|r| r.covered_by(active)))
    }

    pub(super) fn finish(&mut self) -> ContractResult<Option<ExactCheckpointOrigin>> {
        bail_if!(
            self.stage != ExactPopulationCheckpointStageV1::Complete
                || self.active.is_none()
                || (self.pending_manual.is_some() && self.follow_up.is_none()),
            ConsolidationGenerationMismatch
        );
        self.last_completed = self.active.take();
        self.stage = ExactPopulationCheckpointStageV1::Idle;
        Ok(self.follow_up.take())
    }
}
