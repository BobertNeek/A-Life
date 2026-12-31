use std::ops::{Deref, DerefMut};

use alife_core::{BrainPhenotype, ContractError, ContractResult, OrganismId, Tick};
use alife_gpu_backend::{GpuBrainHandle, GpuClosedLoopBackend};

use crate::bail_if;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuSessionConsumerKind {
    Gameplay,
    Training,
    Challenge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuSessionFailStopCause {
    DeviceLost,
    BackendUnavailable,
    CheckpointRestoreFailed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DurableGpuCheckpointRef {
    pub checkpoint_tick: Tick,
    pub manifest_digest: String,
    pub neural_state_digest: [u64; 4],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DurableGpuCheckpointMonotonicityPermit {
    checkpoint: DurableGpuCheckpointRef,
}

impl DurableGpuCheckpointRef {
    pub fn try_new(
        checkpoint_tick: Tick,
        manifest_digest: String,
        neural_state_digest: [u64; 4],
    ) -> ContractResult<Self> {
        let valid = manifest_digest
            .strip_prefix("fnv1a64:")
            .is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        bail_if!(!valid || neural_state_digest == [0; 4], ContractError::InvalidId);
        Ok(Self { checkpoint_tick, manifest_digest, neural_state_digest })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSessionAuthorityState {
    Ready,
    FailedStop { cause: GpuSessionFailStopCause },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSessionAuthority {
    consumer: GpuSessionConsumerKind,
    state: GpuSessionAuthorityState,
    latest_durable_checkpoint: Option<DurableGpuCheckpointRef>,
}

impl GpuSessionAuthority {
    pub const fn new(consumer: GpuSessionConsumerKind) -> Self {
        Self { consumer, state: GpuSessionAuthorityState::Ready, latest_durable_checkpoint: None }
    }
    pub const fn consumer(&self) -> GpuSessionConsumerKind {
        self.consumer
    }
    pub const fn state(&self) -> &GpuSessionAuthorityState {
        &self.state
    }
    pub fn latest_durable_checkpoint(&self) -> Option<&DurableGpuCheckpointRef> {
        self.latest_durable_checkpoint.as_ref()
    }
    pub fn note_durable_checkpoint(&mut self, checkpoint: DurableGpuCheckpointRef) -> ContractResult<()> {
        let permit = self.prevalidate_durable_checkpoint(checkpoint)?;
        self.install_prevalidated_durable_checkpoint(permit);
        Ok(())
    }
    pub fn prevalidate_durable_checkpoint(
        &self,
        checkpoint: DurableGpuCheckpointRef,
    ) -> ContractResult<DurableGpuCheckpointMonotonicityPermit> {
        bail_if!(
            self.latest_durable_checkpoint
                .as_ref()
                .is_some_and(|c| checkpoint.checkpoint_tick.raw() < c.checkpoint_tick.raw()),
            ContractError::BrainActivitySequenceMismatch
        );
        Ok(DurableGpuCheckpointMonotonicityPermit { checkpoint })
    }
    pub fn install_prevalidated_durable_checkpoint(&mut self, permit: DurableGpuCheckpointMonotonicityPermit) {
        self.latest_durable_checkpoint = Some(permit.checkpoint);
    }
    pub fn fail_stop(&mut self, cause: GpuSessionFailStopCause) {
        if matches!(self.state, GpuSessionAuthorityState::Ready) {
            self.state = GpuSessionAuthorityState::FailedStop { cause };
        }
    }
    pub fn ensure_neural_actions_available(&self) -> ContractResult<()> {
        match self.state {
            GpuSessionAuthorityState::Ready => Ok(()),
            GpuSessionAuthorityState::FailedStop { .. } => Err(ContractError::NeuralBackendUnavailable),
        }
    }
}

pub struct GpuAuthoritativeSession {
    backend: GpuClosedLoopBackend,
    authority: GpuSessionAuthority,
    #[cfg(feature = "gpu-tests")]
    forced_admission_failures_remaining: u8,
}

impl GpuAuthoritativeSession {
    #[cfg(feature = "gpu-tests")]
    pub fn new_software_vulkan_training_test() -> ContractResult<Self> {
        let backend = GpuClosedLoopBackend::new_software_vulkan_training_test(
            alife_gpu_backend::GpuRuntimeProfile::production_v1(),
        )?;
        Ok(Self::new(backend, GpuSessionConsumerKind::Training))
    }

    pub const fn new(backend: GpuClosedLoopBackend, consumer: GpuSessionConsumerKind) -> Self {
        Self {
            backend,
            authority: GpuSessionAuthority::new(consumer),
            #[cfg(feature = "gpu-tests")]
            forced_admission_failures_remaining: 0,
        }
    }
    alife_core::ref_getters! { authority: &GpuSessionAuthority, backend: &GpuClosedLoopBackend }

    #[cfg(feature = "training-rollout")]
    pub fn tick_memory_batch_training(
        &mut self,
        batch: &alife_gpu_backend::GpuClosedLoopMemoryBatchInput<'_>,
        sampling: &[alife_gpu_backend::GpuTrainingSamplingConfig],
    ) -> ContractResult<Vec<alife_gpu_backend::GpuClosedLoopTick>> {
        self.ensure_neural_actions_available()?;
        bail_if!(self.authority.consumer() != GpuSessionConsumerKind::Training, ContractError::InvalidDecisionEvidence);
        self.backend.tick_memory_batch_training(batch, sampling).inspect_err(|e| self.record_contract_failure(e))
    }

    pub fn ensure_neural_actions_available(&self) -> ContractResult<()> {
        #[cfg(feature = "gpu-tests")]
        bail_if!(self.backend.is_software_training_test(), ContractError::NeuralBackendUnavailable);
        self.authority.ensure_neural_actions_available()
    }
    pub fn note_durable_checkpoint(&mut self, cp: DurableGpuCheckpointRef) -> ContractResult<()> {
        self.authority.note_durable_checkpoint(cp)
    }
    pub fn prevalidate_durable_checkpoint(
        &self,
        cp: DurableGpuCheckpointRef,
    ) -> ContractResult<DurableGpuCheckpointMonotonicityPermit> {
        self.authority.prevalidate_durable_checkpoint(cp)
    }
    pub fn install_prevalidated_durable_checkpoint(&mut self, permit: DurableGpuCheckpointMonotonicityPermit) {
        self.authority.install_prevalidated_durable_checkpoint(permit);
    }
    pub fn fail_stop(&mut self, cause: GpuSessionFailStopCause) {
        self.authority.fail_stop(cause);
    }
    pub fn record_contract_failure(&mut self, error: &ContractError) {
        if *error == ContractError::NeuralBackendUnavailable {
            self.fail_stop(GpuSessionFailStopCause::BackendUnavailable);
        }
    }

    pub fn insert_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
    ) -> ContractResult<GpuBrainHandle> {
        self.ensure_neural_actions_available()?;
        #[cfg(feature = "gpu-tests")]
        if self.forced_admission_failures_remaining > 0 {
            self.forced_admission_failures_remaining -= 1;
            return Err(ContractError::NeuralBackendUnavailable);
        }
        self.backend.insert_brain(organism_id, phenotype).inspect_err(|e| self.record_contract_failure(e))
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_admission_failures_for_test(&mut self, failure_count: u8) {
        self.forced_admission_failures_remaining = failure_count;
    }
}

impl Deref for GpuAuthoritativeSession {
    type Target = GpuClosedLoopBackend;
    fn deref(&self) -> &Self::Target {
        &self.backend
    }
}
impl DerefMut for GpuAuthoritativeSession {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.backend
    }
}
